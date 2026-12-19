"""Ostro, run the way its own examples run it."""

from typing import ClassVar

import httpx2

from benchmarks.cases import Case
from benchmarks.frameworks.base import BaseFramework, Model, Outcome
from ostro import Agent, tool
from ostro.messages import Message, Role, Text, ToolCall
from ostro.providers import Anthropic, BaseProvider, OpenAI


class Ostro(BaseFramework):
    """Ostro: a plain agent with the case's tools, made with ``tool``, run to its answer."""

    name: ClassVar[str] = "ostro"

    async def solve(self, case: Case, model: Model) -> Outcome:
        """Run the case with a plain agent; ``Agent.run`` streams every reply."""
        provider: BaseProvider = (
            Anthropic(model=model.name, api_key=model.api_key)
            if model.vendor == "anthropic"
            else OpenAI(model=model.name, api_key=model.api_key)
        )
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
        )
        async with httpx2.AsyncClient(
            base_url=provider.base_url, timeout=600, transport=model.transport,
        ) as client:
            provider.open(client)
            run = await agent.run(case.prompt, history=history)
        names = {function.__name__ for function in case.tools}
        replies = [message for message in run.added if message.role is Role.ASSISTANT]
        calls = [
            part for reply in replies for part in reply.parts
            if isinstance(part, ToolCall) and part.name in names
        ]
        return Outcome(run.output, len(replies), len(calls), run.usage)
