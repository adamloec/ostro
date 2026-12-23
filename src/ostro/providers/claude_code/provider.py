"""ClaudeCode — the provider whose agents are powered by Claude Code.

It is used as any provider is:

    agent = Agent(provider=ClaudeCode(root="my-project"), tools=[look_up_order])
    run = await agent.run("Why does checkout fail?", kernel=kernel)
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Self

from pydantic import Field, model_validator

from ostro.core.messages import Chunk, ToolCall, ToolResult
from ostro.core.prompt import Prompt
from ostro.core.provider import Capability, ListedModel, Price
from ostro.lib.exceptions import ProviderError
from ostro.providers.apis import Anthropic
from ostro.providers.claude_code.account import ClaudeCodeAccount

if TYPE_CHECKING:
    from ostro.providers.claude_code.program import ClaudeCodeProgram


class ClaudeCode(Anthropic):
    """Claude Code, with its own tools, commands and settings, on a Claude plan or an API key.

    It is as it is in a terminal: its system prompt, which the agent's instructions add to, its
    tools and subagents, and the settings, commands, skills, hooks, MCP servers and ``CLAUDE.md``
    of the person and of the project. The agent's own tools are offered beside them. Each tool
    call goes through the run, and Claude Code asks its model for a reply only when the run does,
    so a kernel's plugins, the budgets and ``max_turns`` hold for it as for any provider.

    It sums up long conversations itself, so its agents do not. Its prompt, tools and settings
    are fixed as a run starts, and a plugin that changes them between replies fails the run.

    Attributes:
        adapting: How to get the adapter, for the error when it is missing. It names the version
            this was made for: the part of ACP that carries tools is still changing.
    """

    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {
            Capability.STRUCTURED_OUTPUT,
            Capability.EFFORT,
            Capability.READABLE_THINKING,
            Capability.PROMPT_CACHE,
        },
    )
    adapting: ClassVar[str] = (
        "Install it with npm install -g @agentclientprotocol/claude-agent-acp@0.119.2"
    )

    name: str = Field(default="claude-code", description="The provider's name, in its errors.")
    model: str = Field(
        default="default",
        description="The model Claude Code asks for, by its id or by an alias such as opus. The "
        "default is Claude Code's own choice. Name one by its id for the run to know its context "
        "window and, with an API key, its price.",
    )
    api_key: str = Field(
        default="", repr=False, exclude=True, description="Unused: the account holds the key.",
    )
    account: ClaudeCodeAccount = Field(
        default_factory=ClaudeCodeAccount,
        description="What it runs on: the Claude plan signed in to on this machine, or an API "
        "key.",
    )
    root: Path = Field(
        default=Path(),
        description="The folder it works in. Its tools that only read are kept to it. A shell "
        "command, or a write that is approved, is not.",
    )
    adapter: str = Field(
        default="claude-agent-acp", description="The program that speaks ACP for Claude Code.",
    )
    titled: bool = Field(
        default=False,
        description="Have Claude Code give each conversation a title, as it does in a terminal, "
        "and put it on each reply, as ``title``. It asks a small model for it once, beside the "
        "first reply.",
    )

    @model_validator(mode="after")
    def on_a_plan(self) -> Self:
        """Charge nothing for a reply that a plan pays for."""
        if self.account.api_key is None:
            self.price = Price(input=0, output=0)
        return self

    @property
    def compacts(self) -> bool:
        """Never when asked: Claude Code sums its conversation up by itself."""
        return False

    @property
    def compact_at_tokens(self) -> int | None:
        """None: Claude Code sums its conversation up by itself."""
        return None

    def program(self, perform: Callable[[ToolCall], Awaitable[object]]) -> ClaudeCodeProgram:
        """Return a Claude Code for one run, which starts with the first reply.

        Raises:
            SignInError: The extra that runs it is not installed.
        """
        try:
            from ostro.providers.claude_code.program import ClaudeCodeProgram
        except ImportError as error:
            raise self.account.failure("Install ostro[claude-code] to run Claude Code") from error
        return ClaudeCodeProgram(self, perform)

    async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Yield one reply outside a run, from a Claude Code of its own that has no tools."""
        program = self.program(self.refuse)
        try:
            alone = prompt.model_copy(update={"use_tools": False})
            async with aclosing(program.stream(alone)) as chunks:
                async for chunk in chunks:
                    yield chunk
        finally:
            await program.close()

    async def list_models(self) -> list[ListedModel]:
        """Return the models Claude Code offers, by their full ids. No model is asked anything.

        Raises:
            SignInError: Claude Code or its adapter is missing.
            ProviderError: Claude Code did not say.
        """
        return await self.program(self.refuse).models()

    @staticmethod
    async def refuse(call: ToolCall) -> ToolResult:
        """Refuse a tool call that is made outside a run.

        Raises:
            ProviderError: Always.
        """
        raise ProviderError("Claude Code calls tools only in a run", retryable=False)
