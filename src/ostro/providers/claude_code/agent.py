"""ClaudeCode — an agent whose replies and built-in tools are Claude Code's.

    agent = ClaudeCode(root="my-project", tools=[look_up_order])
    run = await agent.run("Why does checkout fail?", kernel=kernel)

It goes through Ostro's own loop, so a kernel's plugins, budgets and limits hold for it as for
any other agent.
"""

from collections.abc import AsyncGenerator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Self, cast

from pydantic import Field, field_validator, model_validator

from ostro.core.agent import Agent
from ostro.core.durability import BaseDurability
from ostro.core.kernel import Context
from ostro.core.messages import Chunk, Content, Message, Text, ToolCall, ToolResult
from ostro.core.prompt import Prompt
from ostro.core.provider import BaseProvider, Capability
from ostro.core.run import Run
from ostro.core.skills import Skill
from ostro.core.tools import Tool
from ostro.lib.exceptions import ProviderError, ServiceUnavailableError
from ostro.providers.anthropic import Anthropic
from ostro.providers.claude_code.account import ClaudeCodeAccount
from ostro.providers.claude_code.builtin import BuiltIn
from ostro.providers.claude_code.process import ClaudeCodeProcess


class ClaudeCodeModel(Anthropic):
    """The model Claude Code asks: its name, window and price, for what reads them of a provider.

    It answers only in a ``ClaudeCode`` run, whose program asks for each reply.
    """

    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {
            Capability.STRUCTURED_OUTPUT,
            Capability.EFFORT,
            Capability.READABLE_THINKING,
            Capability.PROMPT_CACHE,
        },
    )

    name: str = Field(default="claude-code", description="The provider's name, in its errors.")
    api_key: str = Field(
        default="", repr=False, exclude=True, description="Unused: the account holds the key.",
    )

    async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Refuse: there is no request to send outside a run of Claude Code.

        Raises:
            ProviderError: Always.
        """
        raise ProviderError(
            "Claude Code answers only in a run of its own agent. For a model to call directly, "
            "use the Anthropic provider",
            context={"provider": self.name},
            retryable=False,
        )
        yield


@dataclass
class ClaudeCodeRun[T](Run[T]):
    """A run whose replies and built-in tools are those of a Claude Code program of its own.

    Attributes:
        process: The program, started at the first reply and stopped when the run ends.

    Raises:
        ValueError: It was given a history or a session.
    """

    process: ClaudeCodeProcess = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Refuse what Claude Code cannot go on from yet."""
        super().__post_init__()
        if self.history or self.session is not None:
            raise ValueError("ClaudeCode does not go on from a history or a session yet")
        self.process = ClaudeCodeProcess(self)

    @asynccontextmanager
    async def opened(self, ctx: Context) -> AsyncGenerator[Run[T]]:
        """Set the run up as any other, and stop its Claude Code when it ends.

        Raises:
            ValueError: The kernel's runs are durable, which Claude Code's cannot be yet.
        """
        try:
            ctx.get(BaseDurability)
        except ServiceUnavailableError:
            pass
        else:
            raise ValueError("ClaudeCode does not run in a durable run yet")
        async with super().opened(ctx), self.process:
            yield self

    def ask(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Stream Claude Code's next reply, charged in the agent's ledger like any other."""
        return self.agent.ask(prompt, self.process.stream)

    async def use(self, tool: Tool, call: ToolCall) -> ToolResult:
        """Run ``tool``, or for a built-in one, let Claude Code run it and return what it got."""
        if self.process.runs(tool):
            return await self.process.use(call)
        return await super().use(tool, call)

    async def perform(self, call: ToolCall) -> ToolResult:
        """Run ``call`` through ``RunTool``, and give Claude Code what came of it."""
        self.process.expect(call)
        result = await super().perform(call)
        self.process.settle(call, result)
        return result

    @property
    def text(self) -> str:
        """The model's answer. One with an output type leaves out what it said on the way."""
        said = [part.text for part in self.added[-1].parts if isinstance(part, Text)]
        return "".join(said if self.agent.output is str else said[-1:])


class ClaudeCode[T = str](Agent[T]):
    """An agent run by Claude Code, on a Claude plan or an API key.

    It takes what ``Agent`` does: tools, MCP servers, skills, an output type, limits, a ledger
    and a kernel's plugins. Claude Code brings its system prompt, which ``instructions`` add to,
    and its built-in tools. Each of its tool calls goes through ``RunTool``, and it asks its
    model for a reply only when the run does, so ``Approvals``, the budgets and ``max_turns``
    hold for it. Its settings files, hooks, plugins, memory and MCP servers are not loaded, since
    they would run where Ostro does not see them.

    Claude Code takes its prompt, tools and settings once, as a run starts. A plugin that changes
    them between replies, such as ``AdaptiveEffort`` or ``ToolSearch``, fails the run. It sums up
    long conversations itself, so it takes no ``compact_at_tokens``. ``result_chars`` cuts the
    results of the agent's own tools, not of the built-in ones.

    Raises:
        ValueError: It was given a provider or ``compact_at_tokens``, or a built-in tool that is
            not one.
    """

    name: str = Field(
        default="claude-code", description="The agent's name, as its traces give it.",
    )
    model: str = Field(
        default="default",
        description="The model Claude Code asks for, by its id or by an alias such as opus. "
        "The default is Claude Code's own choice for the account. Name one by its id for the "
        "run to know its context window and, with an API key, its price.",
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
    builtin_tools: list[str] = Field(
        default_factory=lambda: list(BuiltIn.all()),
        description="Which of Claude Code's own tools it may use, by name. A tool of the agent's "
        "with the same name takes its place.",
    )
    provider: BaseProvider = Field(
        default=cast("BaseProvider", None),
        description="The model as other agents describe theirs. It is made from ``model`` and "
        "``account``, and cannot be given.",
    )
    compact_at_tokens: int | None = Field(
        default=None,
        description="Always None: Claude Code sums up long conversations itself.",
    )

    @field_validator("builtin_tools")
    @classmethod
    def known(cls, names: list[str]) -> list[str]:
        """Refuse a built-in tool Ostro does not offer."""
        unknown = set(names) - set(BuiltIn.all())
        if unknown:
            raise ValueError(
                f"{', '.join(sorted(unknown))}: not among {', '.join(BuiltIn.all())}",
            )
        return names

    @model_validator(mode="after")
    def described(self) -> Self:
        """Make the provider, and refuse what Claude Code does itself."""
        if self.provider is not None:
            raise ValueError("ClaudeCode asks its own model: set model and account")
        if self.compact_at_tokens is not None:
            raise ValueError("Claude Code sums up long conversations itself")
        self.provider = ClaudeCodeModel(model=self.model)
        if self.account.api_key is None:
            self.provider.price = None
        return self

    def begin(
        self, prompt: Content | None, history: Sequence[Message], session: str | None,
    ) -> Run[T]:
        """Return a run with a Claude Code of its own, which starts with the first reply."""
        return ClaudeCodeRun(self, prompt, list(history), session)

    async def toolbox(self, servers: AsyncExitStack, skills: Sequence[Skill]) -> list[Tool]:
        """Return Claude Code's built-in tools, then the agent's own."""
        known = BuiltIn.all()
        own = await super().toolbox(servers, skills)
        return [*(known[name] for name in self.builtin_tools), *own]
