"""Agent — a model with its instructions and tools, and the runs that drive it to an answer."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from ostro.kernel import Kernel
from ostro.lib.exceptions import ProviderError
from ostro.messages import Message, Part, Role, StopReason, Text, Thinking, ToolCall, Usage
from ostro.providers import BaseProvider, Effort, Prompt, ProviderFor
from ostro.tools import ListTools, RunTool, Tool


@dataclass(frozen=True)
class Run:
    """One run of an agent: the conversation it went on from, and what it added.

    A run from ``Agent.stream`` goes as you iterate it. It yields each piece of text and
    reasoning as the model writes it, each tool call as the model makes it, and each tool result
    as the tool returns. ``added`` grows as it goes, and the run is done when the iteration ends.
    ``Agent.run`` returns a run that is done.

    Attributes:
        history: The messages the run went on from.
        added: The prompt, each reply, and after a reply that called tools, their results.
        parts: What the run yields as it goes.
    """

    history: list[Message]
    added: list[Message]
    parts: AsyncIterator[Part] = field(repr=False)

    def __aiter__(self) -> AsyncIterator[Part]:
        return self.parts

    @property
    def messages(self) -> list[Message]:
        """The whole conversation, to pass as the next run's history."""
        return [*self.history, *self.added]

    @property
    def text(self) -> str:
        """The text of the last message: the model's answer, once the run is done."""
        return "".join(part.text for part in self.added[-1].parts if isinstance(part, Text))

    @property
    def usage(self) -> Usage:
        """The tokens the run's own replies used."""
        return sum((message.usage for message in self.added if message.usage), Usage())


class Agent(BaseModel):
    """An agent: a model, its instructions and tools, and the loop that runs it.

    It keeps no state between runs: pass one run's ``messages`` as the next one's ``history`` to
    go on with a conversation. Each run happens in its own scope of a kernel. Given none, a run
    makes a private kernel, so an agent with its own provider and tools needs nothing else. Given
    a host's kernel, it also reaches the providers, tools and wrappers the plugins offer. For a
    different loop, subclass it and override ``loop``.
    """

    model: str = Field(description="The provider and the model, such as anthropic:claude-opus-5-5.")
    provider: BaseProvider | None = Field(
        default=None,
        description="The provider that serves the model. None uses the one a kernel's plugins "
        "load for the model's provider name.",
    )
    instructions: str = Field(
        default="", description="The system prompt, sent ahead of the conversation when set.",
    )
    effort: Effort | None = Field(default=None, description="How hard the model works.")
    max_turns: int = Field(
        default=50,
        description="The most replies one run asks for. A run ends there even while the model "
        "is still calling tools.",
    )
    tools: list[Tool] = Field(
        default_factory=list,
        description="Tools for this agent's runs, offered alongside any a kernel's plugins offer.",
    )

    def stream(
        self, prompt: str, *, history: Sequence[Message] = (), kernel: Kernel | None = None,
    ) -> Run:
        """Start a run on ``prompt`` that goes as you iterate it.

        Args:
            prompt: What the user asks.
            history: The conversation to go on from, such as an earlier run's ``messages``.
            kernel: The kernel to run in, for what its plugins offer. None runs in a private one.
        """
        before = list(history)
        added = [Message(role=Role.USER, parts=[Text(text=prompt)])]
        return Run(history=before, added=added, parts=self.loop(before, added, kernel))

    async def run(
        self, prompt: str, *, history: Sequence[Message] = (), kernel: Kernel | None = None,
    ) -> Run:
        """Run the agent on ``prompt`` until the model answers, and return the finished run.

        It takes the same arguments as ``stream``.

        Raises:
            ProviderError: No provider serves the model, or the provider failed.
        """
        run = self.stream(prompt, history=history, kernel=kernel)
        async for _ in run:
            pass
        return run

    async def loop(
        self, history: list[Message], added: list[Message], kernel: Kernel | None,
    ) -> AsyncGenerator[Part]:
        """Run the model until it stops calling tools, yielding what happens as it happens.

        Each reply streams as text and thinking parts holding just what each chunk added. A
        reply's tool calls are yielded, then run together, each through ``RunTool``; their
        results go back as one message and are yielded in the order of the calls. A call to a
        tool nobody offers comes back as an error the model reads.

        Args:
            history: The conversation before the run.
            added: The run's messages, starting with the prompt. Each reply and each message of
                tool results is appended as it completes.
            kernel: The kernel to run in. None runs in a private one, closed when the run ends.

        Raises:
            ProviderError: No provider serves the model, or the provider failed.
        """
        async with nullcontext(kernel) if kernel else Kernel() as host, host.root.scope() as ctx:
            ctx.on(ListTools, ListTools.offering(*self.tools))
            name, _, model_id = self.model.partition(":")
            lookup = ProviderFor(name=name)
            answering = self.provider.answer if self.provider else ctx.ask
            provider = await answering(lookup)
            if provider is None or not model_id:
                raise ProviderError(
                    f"No provider serves {self.model!r}; name the model as provider:model, such "
                    "as anthropic:claude-opus-5-5, and give the agent that provider or load its "
                    "plugin",
                    context={"model": self.model},
                )
            tools = {tool.name: tool for tool in await ctx.call(ListTools(), ListTools.nothing)}
            specs = [tool.spec() for tool in tools.values()]
            brief = Message(role=Role.SYSTEM, parts=[Text(text=self.instructions)])
            lead = [brief] if self.instructions else []
            for _ in range(self.max_turns):
                transcript = [*lead, *history, *added]
                prompt = Prompt(
                    model=model_id, messages=transcript, tools=specs, effort=self.effort,
                )
                reply = Message(role=Role.ASSISTANT)
                async for chunk in provider.stream(prompt):
                    reply.absorb(chunk)
                    opened = chunk.part.text if isinstance(chunk.part, Text | Thinking) else ""
                    piece = reply.parts[chunk.index] if opened or chunk.text else None
                    if isinstance(piece, Text | Thinking):
                        yield type(piece)(text=opened + chunk.text)
                added.append(reply)
                calls = [part for part in reply.parts if isinstance(part, ToolCall)]
                if reply.stop is not StopReason.TOOL_CALLS or not calls:
                    break
                for call in calls:
                    yield call
                runs = [RunTool(call=call, tool=tools.get(call.name)) for call in calls]
                results = await asyncio.gather(*(ctx.call(run, RunTool.execute) for run in runs))
                added.append(Message(role=Role.USER, parts=list(results)))
                for result in results:
                    yield result
