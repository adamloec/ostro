"""Agent — a model with its instructions and tools, and the runs that drive it to an answer."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, cast

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from ostro.kernel import Kernel
from ostro.lib.exceptions import OutputError
from ostro.messages import Message, Part, Role, StopReason, Text, Thinking, ToolCall, Usage
from ostro.providers import BaseProvider, Effort, Prompt
from ostro.tools import ListTools, RunTool, Tool


@dataclass
class Run[T]:
    """One run of an agent: the conversation it went on from, what it added, and its answer.

    A run from ``Agent.stream`` goes as you iterate it. It yields each piece of text and
    reasoning as the model writes it, each tool call as the model makes it, and each tool result
    as the tool returns. ``added`` grows as it goes, and the run is done when the iteration ends.
    ``Agent.run`` returns a run that is done.

    Attributes:
        history: The messages the run went on from.
        added: The prompt, each reply, and after a reply that called tools, their results.
        parts: What the run yields as it goes.
        output: The final answer as the agent's output type, set when the run is done.
    """

    history: list[Message]
    added: list[Message]
    parts: AsyncIterator[Part] = field(init=False, repr=False)
    output: T = field(init=False)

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


class Agent[T = str](BaseModel):
    """An agent: a provider and the model it asks for, instructions, tools, and the run loop.

    ``T`` is the type of its final answer: ``str`` unless ``output`` names another. It keeps no
    state between runs: pass one run's ``messages`` as the next one's ``history`` to go on with
    a conversation. Each run happens in its own scope of a kernel. Given none, a run
    makes a private kernel, so an agent needs nothing but its provider. Given a host's kernel, it
    also reaches the tools and wrappers the plugins offer. For a different loop, subclass it and
    override ``loop``.
    """

    provider: BaseProvider = Field(
        description="The provider and the model it asks for, such as "
        "Anthropic(model=\"claude-opus-5-5\", api_key=...).",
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
    output: type[T] = Field(
        default=cast("type[T]", str),
        description="The type of the final answer: str for free text, or a type pydantic "
        "validates, such as a model, which the answer must match as JSON. A provider that can "
        "constrain output to a schema is asked to; an answer that does not fit goes back to the "
        "model with the validation error, within max_turns.",
    )

    def stream(
        self,
        prompt: str,
        *,
        history: Sequence[Message] = (),
        deps: Any = None,
        kernel: Kernel | None = None,
    ) -> Run[T]:
        """Start a run on ``prompt`` that goes as you iterate it.

        Args:
            prompt: What the user asks.
            history: The conversation to go on from, such as an earlier run's ``messages``.
            deps: What the tools need from the caller, such as a database or the user, given to
                each tool that takes ``deps`` and to ``RunTool`` wrappers.
            kernel: The kernel to run in, for what its plugins offer. None runs in a private one.
        """
        added = [Message(role=Role.USER, parts=[Text(text=prompt)])]
        run: Run[T] = Run(history=list(history), added=added)
        run.parts = self.loop(run, deps, kernel)
        return run

    async def run(
        self,
        prompt: str,
        *,
        history: Sequence[Message] = (),
        deps: Any = None,
        kernel: Kernel | None = None,
    ) -> Run[T]:
        """Run the agent on ``prompt`` until the model answers, and return the finished run.

        It takes the same arguments as ``stream``.

        Raises:
            ProviderError: The provider refused the request or broke off a reply.
            OutputError: No answer fit the output type within ``max_turns``.
        """
        run = self.stream(prompt, history=history, deps=deps, kernel=kernel)
        async for _ in run:
            pass
        return run

    async def loop(self, run: Run[T], deps: Any, kernel: Kernel | None) -> AsyncGenerator[Part]:
        """Run the model until it answers, yielding what happens as it happens.

        Each reply streams as text and thinking parts holding just what each chunk added. A
        reply's tool calls are yielded, then run together, each through ``RunTool``; their
        results go back as one message and are yielded in the order of the calls. A call to a
        tool nobody offers comes back as an error the model reads. A reply without calls is the
        answer, validated as ``output``; one that does not fit goes back with the error.

        Args:
            run: The run to drive. Each reply and each message of tool results joins its
                ``added`` as it completes, and its ``output`` is set at the end.
            deps: The dependencies each tool call is run with.
            kernel: The kernel to run in. None runs in a private one, closed when the run ends.

        Raises:
            ProviderError: The provider refused the request or broke off a reply.
            OutputError: No answer fit the output type within ``max_turns``.
        """
        async with nullcontext(kernel) if kernel else Kernel() as host, host.root.scope() as ctx:
            ctx.on(ListTools, ListTools.offering(*self.tools))
            tools = {tool.name: tool for tool in await ctx.call(ListTools(), ListTools.nothing)}
            specs = [tool.spec() for tool in tools.values()]
            brief = Message(role=Role.SYSTEM, parts=[Text(text=self.instructions)])
            lead = [brief] if self.instructions else []
            adapter = TypeAdapter(self.output)
            schema = None if self.output is str else adapter.json_schema()
            validate = adapter.validate_python if schema is None else adapter.validate_json
            for _ in range(self.max_turns):
                transcript = [*lead, *run.history, *run.added]
                prompt = Prompt(messages=transcript, tools=specs, effort=self.effort, output=schema)
                reply = Message(role=Role.ASSISTANT)
                async for chunk in self.provider.stream(prompt):
                    reply.absorb(chunk)
                    opened = chunk.part.text if isinstance(chunk.part, Text | Thinking) else ""
                    piece = reply.parts[chunk.index] if opened or chunk.text else None
                    if isinstance(piece, Text | Thinking):
                        yield type(piece)(text=opened + chunk.text)
                run.added.append(reply)
                calls = [part for part in reply.parts if isinstance(part, ToolCall)]
                if reply.stop is not StopReason.TOOL_CALLS or not calls:
                    try:
                        run.output = validate(run.text)
                    except ValidationError as error:
                        retry = Text(text=f"The answer does not fit the output schema. {error}")
                        run.added.append(Message(role=Role.USER, parts=[retry]))
                        continue
                    return
                for call in calls:
                    yield call
                runs = [RunTool(call, tools.get(call.name), deps) for call in calls]
                results = await asyncio.gather(*(ctx.call(run, RunTool.execute) for run in runs))
                run.added.append(Message(role=Role.USER, parts=list(results)))
                for result in results:
                    yield result
            if schema is not None:
                raise OutputError(
                    f"No answer fit {self.output.__name__} within {self.max_turns} turns",
                    context={"output": self.output.__name__, "turns": self.max_turns},
                )
            run.output = validate(run.text)
