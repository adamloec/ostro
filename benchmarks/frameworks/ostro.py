"""Ostro, run the way its own examples run it."""

from typing import Any, ClassVar

import httpx2
from pydantic import BaseModel

from benchmarks.cases import Case
from benchmarks.frameworks.base import BaseFramework, Model, Outcome
from ostro import Agent, tool
from ostro.kernel import BasePlugin, Kernel
from ostro.messages import Message, Role, Text, ToolCall
from ostro.providers import Anthropic, BaseProvider, OpenAI, Settings


class Ostro(BaseFramework):
    """Ostro: a plain agent with the case's tools, made with ``tool``, run to its answer.

    A lever, Ostro with one thing it sends the model changed, is a subclass that sets its
    ``settings`` or ``plugins``, or overrides ``provider``.

    Attributes:
        settings: How the agent asks for each reply.
        plugins: Plugins loaded into the run's kernel, each with its configuration.
    """

    name: ClassVar[str] = "ostro"
    settings: ClassVar[Settings] = Settings()
    plugins: ClassVar[tuple[tuple[type[BasePlugin[Any]], BaseModel | None], ...]] = ()

    def provider(self, model: Model) -> BaseProvider:
        """Return the provider of the model's vendor."""
        if model.vendor == "anthropic":
            return Anthropic(model=model.name, api_key=model.api_key)
        return OpenAI(model=model.name, api_key=model.api_key)

    async def solve(self, case: Case, model: Model) -> Outcome:
        """Run the case with a plain agent; ``Agent.run`` streams every reply."""
        provider = self.provider(model)
        history = [
            Message(role=role, parts=[Text(text=said)])
            for asked, answered in case.history
            for role, said in ((Role.USER, asked), (Role.ASSISTANT, answered))
        ]
        agent = Agent(
            provider=provider,
            instructions=case.instructions,
            tools=[tool(function) for function in case.tools],
            output=case.output,
            settings=self.settings,
        )
        async with (
            httpx2.AsyncClient(
                base_url=provider.base_url, timeout=600, transport=model.transport,
            ) as client,
            Kernel() as kernel,
        ):
            provider.open(client)
            for plugin, config in self.plugins:
                await kernel.load(plugin, config)
            run = await agent.run(case.prompt, history=history, kernel=kernel)
        names = {function.__name__ for function in case.tools}
        replies = [message for message in run.added if message.role is Role.ASSISTANT]
        calls = [
            part for reply in replies for part in reply.parts
            if isinstance(part, ToolCall) and part.name in names
        ]
        return Outcome(run.output, len(replies), len(calls), run.usage)
