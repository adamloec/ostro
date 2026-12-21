"""The errand's workflow on each framework, and the activities of the one written by hand."""

from datetime import timedelta
from typing import Any

from temporalio import activity, workflow

with workflow.unsafe.imports_passed_through():
    from pydantic_ai.durable_exec.temporal import PydanticAIWorkflow

    from ostro.kernel import Kernel
    from ostro.plugins.durability.temporal import Temporal
    from tests.performance.durable.agents import Errand, agents, rival


@activity.defn
async def think(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the next reply to the conversation."""
    found = sum(message["role"] == "tool" for message in messages)
    if found == int(messages[0]["text"]):
        return {"role": "assistant", "text": "Done."}
    return {"role": "assistant", "call": {"id": str(found), "name": "look_0", "number": found}}


@activity.defn
async def look(number: int) -> str:
    """Return what a call finds."""
    return await Errand.look(number)


@workflow.defn
class ByHand:
    """Runs the errand with no framework."""

    @workflow.run
    async def run(self, prompt: str) -> str:
        """Return the answer."""
        messages: list[dict[str, Any]] = [{"role": "user", "text": prompt}]
        limit = timedelta(seconds=60)
        while True:
            reply = await workflow.execute_activity(think, messages, start_to_close_timeout=limit)
            messages.append(reply)
            if "call" not in reply:
                return reply["text"]
            call = reply["call"]
            text = await workflow.execute_activity(
                look, call["number"], start_to_close_timeout=limit,
            )
            messages.append({"role": "tool", "id": call["id"], "text": text})


@workflow.defn
class ByOstro:
    """Runs the errand with one of Ostro's agents."""

    @workflow.run
    async def run(self, prompt: str, name: str) -> str:
        """Return the answer."""
        agent = agents[name]
        session = workflow.info().workflow_id if agent.store else None
        async with Kernel() as kernel:
            await kernel.load(Temporal())
            run = await agent.run(prompt, session=session, kernel=kernel)
        return run.text


@workflow.defn
class ByPydanticAI(PydanticAIWorkflow):
    """Runs the errand with pydantic-ai's agent."""

    __pydantic_ai_agents__ = [rival]

    @workflow.run
    async def run(self, prompt: str) -> str:
        """Return the answer."""
        return (await rival.run(prompt)).output
