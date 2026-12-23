"""What a durable run costs, measured the same way for each way of running the errand."""

import asyncio
import gc
import statistics
import time
import uuid
from collections.abc import Callable, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any, ClassVar

from pydantic_ai.durable_exec.temporal import PydanticAIPlugin
from temporalio.client import Client, WorkflowHandle
from temporalio.plugin import SimplePlugin
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Replayer, Worker

from ostro.plugins.durability.temporal import OstroPlugin
from tests.performance.durable.agents import Places, agents
from tests.performance.durable.workflows import ByHand, ByOstro, ByPydanticAI, look, think


@dataclass(frozen=True)
class Cost:
    """What one errand cost, each time at the middle of its rounds.

    Attributes:
        wall_ms: From starting the workflow to its answer, one run at a time.
        cpu_ms: The processor time of the client and worker, one run at a time.
        per_second: The runs finished a second when many start at once.
        steps: The activities it ran.
        history_kb: How much its workflow's history holds.
        replay_ms: How long a worker that lost the run takes to rebuild it from its history.
    """

    wall_ms: float
    cpu_ms: float
    per_second: float
    steps: int
    history_kb: float
    replay_ms: float


@dataclass(frozen=True)
class Way:
    """One way of running the errand.

    Attributes:
        flow: Its workflow.
        plugins: Returns the Temporal plugins its client takes.
        arguments: What its workflow is given after the prompt.
        activities: The activities its plugins do not register.
    """

    flow: type[Any]
    plugins: Callable[[], list[SimplePlugin]]
    arguments: tuple[str, ...] = ()
    activities: tuple[Callable[..., Any], ...] = ()


class Profile:
    """Runs the errand each way on one Temporal server, taking turns so drift favors none.

    Attributes:
        ways: Each way by name: by hand, by Ostro keeping a session, the same with tools its
            worker's plugin offers, by Ostro with no session, and by pydantic-ai, which has none.
    """

    @staticmethod
    def ostro() -> list[SimplePlugin]:
        """Return Ostro's Temporal plugin, with the errand's agents and a worker's plugin."""
        return [
            OstroPlugin(
                agent=lambda name, given: agents[name],
                plugins=lambda name, given: [Places()] if name == "plugin" else [],
            ),
        ]

    ways: ClassVar[dict[str, Way]] = {
        "by hand": Way(ByHand, list, activities=(think, look)),
        "ostro": Way(ByOstro, ostro, ("session",)),
        "ostro, plugin": Way(ByOstro, ostro, ("plugin",)),
        "ostro, no session": Way(ByOstro, ostro, ("plain",)),
        "pydantic-ai": Way(ByPydanticAI, lambda: [PydanticAIPlugin()]),
    }

    @staticmethod
    async def measure(
        lookups: int, rounds: int, burst: int, names: Sequence[str] = tuple(ways),
    ) -> dict[str, Cost]:
        """Return what the errand costs each way.

        Args:
            lookups: How many tools the errand calls, one a reply.
            rounds: How many times each measure is taken.
            burst: How many runs start at once to count the runs a second.
            names: The ways to measure: all of them unless given.
        """
        ways = {name: Profile.ways[name] for name in names}
        async with (
            await WorkflowEnvironment.start_time_skipping() as env,
            AsyncExitStack() as workers,
        ):
            host = env.client.service_client.config.target_host
            clients: dict[str, Client] = {}
            for name, way in ways.items():
                clients[name] = await Client.connect(host, plugins=way.plugins())
                worker = Worker(
                    clients[name],
                    task_queue=name,
                    workflows=[way.flow],
                    activities=way.activities,
                )
                await workers.enter_async_context(worker)

            async def run(name: str) -> WorkflowHandle[Any, Any]:
                way = ways[name]
                arguments = [str(lookups), *way.arguments]
                handle = await clients[name].start_workflow(
                    way.flow.run, args=arguments, id=str(uuid.uuid4()), task_queue=name,
                )
                assert await handle.result() == "Done."
                return handle

            last = {name: await run(name) for name in ways}
            taken: dict[str, list[tuple[float, ...]]] = {name: [] for name in ways}
            for _ in range(rounds):
                for name, way in ways.items():
                    history = await last[name].fetch_history()
                    replayer = Replayer(workflows=[way.flow], plugins=way.plugins())
                    gc.collect()
                    began, worked = time.perf_counter(), time.process_time()
                    await run(name)
                    wall, cpu = time.perf_counter() - began, time.process_time() - worked
                    began = time.perf_counter()
                    await asyncio.gather(*(run(name) for _ in range(burst)))
                    bursting = time.perf_counter() - began
                    began = time.perf_counter()
                    await replayer.replay_workflow(history)
                    taken[name].append((wall, cpu, bursting, time.perf_counter() - began))

            costs = {}
            for name, times in taken.items():
                events = (await last[name].fetch_history()).events
                wall, cpu, bursting, replay = map(statistics.median, zip(*times, strict=True))
                scheduled = "activity_task_scheduled_event_attributes"
                costs[name] = Cost(
                    wall_ms=wall * 1_000,
                    cpu_ms=cpu * 1_000,
                    per_second=burst / bursting,
                    steps=sum(event.HasField(scheduled) for event in events),
                    history_kb=sum(event.ByteSize() for event in events) / 1_024,
                    replay_ms=replay * 1_000,
                )
            return costs
