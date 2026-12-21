"""The errand's agent on each framework: the same model, the same 40 tools."""

from collections.abc import AsyncGenerator
from typing import Annotated, ClassVar

import pydantic_ai
from pydantic import Field
from pydantic_ai.durable_exec.temporal import TemporalDurability
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

import ostro
from ostro.kernel import BasePlugin, Context
from ostro.messages import Chunk, Message, Role, ToolCall, ToolResult
from ostro.providers import Prompt
from ostro.testing import Scripted, answering, calling
from ostro.tools import ListTools, Tool


class Errand:
    """What is the same on every framework.

    Attributes:
        names: The tools an agent offers. The errand calls the first.
        description: What each says it does, as long as an application's tools say it.
    """

    names: ClassVar[list[str]] = [f"look_{number}" for number in range(40)]
    description: ClassVar[str] = (
        "Look a place up by its number, and read all that is known of it: its name, where it "
        "lies, who runs it, when it opens and closes, and what the last visitors had to say."
    )

    @staticmethod
    async def look(
        number: Annotated[int, Field(description="The place's number, as the list gives it.")],
    ) -> str:
        """Return what a call finds: 4,000 characters."""
        return f"Place {number}. ".ljust(4_000, "x")

    @staticmethod
    def ostro(prompt: Prompt) -> Message:
        """Return the next reply to an Ostro request."""
        parts = [part for message in prompt.messages for part in message.parts]
        found = sum(isinstance(part, ToolResult) for part in parts)
        asked = next(message.text for message in prompt.messages if message.role is Role.USER)
        if found == int(asked):
            return answering("Done.")
        arguments = f'{{"number": {found}}}'
        return calling(ToolCall(id=str(found), name=Errand.names[0], arguments=arguments))

    @staticmethod
    def pydantic_ai(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        """Return the next reply to a pydantic-ai request."""
        parts = [part for message in messages for part in message.parts]
        found = sum(isinstance(part, ToolReturnPart) for part in parts)
        asked = next(part.content for part in parts if isinstance(part, UserPromptPart))
        if found == int(str(asked)):
            return ModelResponse(parts=[TextPart("Done.")])
        call = ToolCallPart(Errand.names[0], {"number": found}, tool_call_id=str(found))
        return ModelResponse(parts=[call])


class Places(BasePlugin):
    """Offers the errand's tools, as a plugin a worker loads for each step does."""

    async def apply(self, ctx: Context) -> None:
        """Offer the tools to every run in the kernel."""
        ctx.on(ListTools, ListTools.offering(*tools))


class Forgetful(Scripted):
    """Answers for the errand, and keeps none of the requests it was sent."""

    async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Stream the next reply."""
        async for chunk in super().stream(prompt):
            yield chunk
        self.prompts.clear()


parameters = Tool.of(Errand.look, None).parameters
tools = [Tool(name, Errand.description, parameters, Errand.look) for name in Errand.names]
agents = {
    "session": ostro.Agent(
        name="session",
        provider=Forgetful(reply=Errand.ostro),
        tools=[*tools],
        store=ostro.MemoryStore(),
    ),
    "plugin": ostro.Agent(
        name="plugin", provider=Forgetful(reply=Errand.ostro), store=ostro.MemoryStore(),
    ),
    "plain": ostro.Agent(name="plain", provider=Forgetful(reply=Errand.ostro), tools=[*tools]),
}
"""Ostro's agent keeping a session, the same with its worker's plugin's tools, and with none."""

rival = pydantic_ai.Agent(
    FunctionModel(Errand.pydantic_ai), name="rival", capabilities=[TemporalDurability()],
)
"""pydantic-ai's agent. It keeps no session: the framework leaves that to the application."""

for name in Errand.names:
    rival.tool_plain(name=name, description=Errand.description)(Errand.look)
