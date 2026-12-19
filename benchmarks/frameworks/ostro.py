"""Ostro, run the way its own examples run it."""

from collections.abc import Sequence
from typing import Any, ClassVar

import httpx2

from benchmarks.frameworks.base import BaseFramework, Model, Outcome
from benchmarks.tasks import Task
from ostro import Agent, tool
from ostro.messages import Message, Role, Text
from ostro.providers import Anthropic, BaseProvider, OpenAI


class Ostro(BaseFramework):
    """Ostro: a plain agent with the task's tools, made with ``tool``."""

    name: ClassVar[str] = "ostro"

    async def solve(self, task: Task, model: Model, history: Sequence[Any] = ()) -> Outcome:
        """Run the task with a plain agent, on an HTTP client closed when it ends."""
        provider: BaseProvider = (
            Anthropic(model=model.name, api_key=model.api_key)
            if model.vendor == "anthropic"
            else OpenAI(model=model.name, api_key=model.api_key)
        )
        agent = Agent(provider=provider, tools=[tool(f) for f in task.tools], output=task.output)
        async with httpx2.AsyncClient(
            base_url=provider.base_url, timeout=600, transport=model.transport,
        ) as client:
            provider.open(client)
            run = await agent.run(task.prompt, history=history)
        replies = [message for message in run.added if message.role is Role.ASSISTANT]
        return Outcome(output=run.output, requests=len(replies), usage=run.usage)

    def conversation(self, messages: int) -> list[Any]:
        """Return the earlier conversation as Ostro messages."""
        return [
            Message(
                role=Role.USER if index % 2 == 0 else Role.ASSISTANT,
                parts=[Text(text=f"Earlier {'question' if index % 2 == 0 else 'answer'} {index}.")],
            )
            for index in range(messages)
        ]
