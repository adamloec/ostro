"""Ostro, run the way its own examples run it."""

from typing import ClassVar

from benchmarks.frameworks.base import BaseFramework, Model, Outcome
from benchmarks.tasks import Task
from ostro import Agent, tool
from ostro.messages import Role
from ostro.providers import Anthropic, BaseProvider, OpenAI


class Ostro(BaseFramework):
    """Ostro: a plain agent with the task's tools, made with ``tool``."""

    name: ClassVar[str] = "ostro"

    async def solve(self, task: Task, model: Model) -> Outcome:
        """Run the task with a plain agent."""
        provider: BaseProvider = (
            Anthropic(model=model.name, api_key=model.api_key)
            if model.vendor == "anthropic"
            else OpenAI(model=model.name, api_key=model.api_key)
        )
        agent = Agent(provider=provider, tools=[tool(f) for f in task.tools], output=task.output)
        run = await agent.run(task.prompt)
        replies = [message for message in run.added if message.role is Role.ASSISTANT]
        return Outcome(output=run.output, requests=len(replies), usage=run.usage)
