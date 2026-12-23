"""ClaudeCodeProgram — one run's Claude Code, reached through ACP and held to the run's loop.

Claude Code has a loop of its own: it asks its model for a reply, runs the reply's tool calls,
and asks again. The run stays in charge through its hooks, which Claude Code waits for:

- Before one of its own tools runs, it waits until the run has performed the call as far as its
  core. A call a plugin refuses never runs.
- After the tool has run, it waits until every plugin has seen the result, and takes the result
  as they left it.
- An agent's own tool runs in Ostro, and Claude Code is given its result.
- After a reply's calls are done, it waits until the run asks for the next reply.

The hooks and the agent's tools are two servers its ACP connection carries. The replies are the
messages of its model, which its adapter passes on as they stream.

When the run ends, each hook still waiting tells Claude Code to stop there. One that was only
dropped would let it go on, and send its model what the run had held back.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from collections import defaultdict
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

from acp import schema

from ostro.core.messages import (
    Chunk,
    Compaction,
    File,
    Message,
    Role,
    Text,
    ToolCall,
    ToolResult,
    Usage,
)
from ostro.core.program import BaseProgram
from ostro.core.prompt import Prompt, ToolSpec
from ostro.core.provider import ListedModel, ModelInfo
from ostro.lib.exceptions import ACPError, OstroException, ProviderError, SignedOutError
from ostro.protocols.acp import ACPConnection, Toolset
from ostro.providers.apis import Anthropic
from ostro.providers.claude_code.builtin import BuiltIn

if TYPE_CHECKING:
    from ostro.providers.claude_code.provider import ClaudeCode


def pending[R]() -> asyncio.Future[R]:
    """Return a future of the running loop."""
    return asyncio.get_running_loop().create_future()


@dataclass
class HeldCall:
    """One tool call, as Claude Code and the run each get to their part of it.

    Attributes:
        allowed: Holds the call as the plugins left it, once the run lets a tool of Claude
            Code's run.
        ran: What the tool returned, once Claude Code has run it.
        settled: What the model is to read, once the run has performed the call.
        replaced: The text the plugins put in place of what the tool returned.
    """

    allowed: asyncio.Future[ToolCall] = field(default_factory=pending)
    ran: asyncio.Future[ToolResult] = field(default_factory=pending)
    settled: asyncio.Future[ToolResult] = field(default_factory=pending)
    replaced: str | None = None

    def taken(self, reads: str) -> bool:
        """Whether ``reads``, what the model is about to read, is what the plugins put in place.

        It holds each line they put in, and not the longest line they took out. Claude Code adds
        words of its own, such as line numbers, so the two are not the same text.
        """
        if self.replaced is None:
            return True
        lines = [line.strip() for line in ClaudeCodeProgram.text(self.ran.result()).splitlines()]
        gone = max((line for line in lines if line not in self.replaced), key=len, default=None)
        put = all(line.strip() in reads for line in self.replaced.splitlines())
        return put and (gone is None or gone not in reads)


class ClaudeCodeProgram(BaseProgram):
    """The Claude Code behind one run, started at its first reply.

    Claude Code saves each conversation under an id, which every reply keeps in its
    ``provider_data``, with its place there. A later run goes on from that place. When what is
    saved is gone, as on another machine, or was cut short, as when Claude Code was killed, it is
    told the conversation instead, its tool calls and results included.

    Attributes:
        server: The name Claude Code knows the agent's own tools by.
        hooks: The name it knows the server of its hooks by.
        events: The hooks the run holds it at.
        given: What each hook is given of the event.
        answering: The tool Claude Code has its model give a typed answer with.
        heard: The messages of Claude Code's the adapter is asked to pass on.
        asking: Its mode that asks about each call it has no rule for. The run answers for those
            it lets run, and the rest, such as a read outside the folder, are refused.
        patience: How long, in seconds, Claude Code waits for a hook: a person may be deciding.
        grace: How long, in seconds, it has to end a turn the run is done with.
        naming: How long, in seconds, the first turn waits at its end for the title, if one is
            wanted.
        unsigned: The code ACP answers with when nobody is signed in.
        stopping: What a hook answers for Claude Code to stop there, with no other request.
        quiet: What keeps Claude Code to what the run sees: no work left running in the
            background, no change of model when a reply is refused, every tool listed from the
            start, and no limit on how long an agent's own tool may take.
        missed: What opens the part of a conversation Claude Code is told of.
        cut_off: What it is told when a run goes on with nothing new to say.
        unfinished: What the model reads for a call of the run's that never finished.
        lost: What it reads for a call that was running in a Claude Code that is no more.
    """

    server: ClassVar[str] = "ostro"
    hooks: ClassVar[str] = "ostro-hooks"
    events: ClassVar[tuple[str, ...]] = (
        "PreToolUse", "PostToolUse", "PostToolUseFailure", "PostToolBatch",
    )
    given: ClassVar[tuple[str, ...]] = (
        "hook_event_name", "agent_id", "tool_name", "tool_use_id", "tool_input", "tool_response",
        "tool_calls", "error",
    )
    answering: ClassVar[str] = "StructuredOutput"
    heard: ClassVar[tuple[str, ...]] = ("stream_event", "assistant", "user", "result", "system")
    asking: ClassVar[str] = "default"
    patience: ClassVar[int] = 1_000_000
    grace: ClassVar[float] = 1
    naming: ClassVar[float] = 5
    unsigned: ClassVar[int] = -32000
    stopping: ClassVar[dict[str, Any]] = {
        "continue": False, "stopReason": "The run was stopped.",
    }
    quiet: ClassVar[dict[str, str]] = {
        "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1",
        "CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK": "1",
        "CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT": "0",
        "ENABLE_TOOL_SEARCH": "false",
    }
    missed: ClassVar[str] = "This happened in our conversation, and you have not seen it yet:"
    cut_off: ClassVar[str] = "You were cut off. Go on from where you were."
    unfinished: ClassVar[str] = "The run was stopped before this call finished."
    lost: ClassVar[str] = (
        "This call was cut off when Claude Code was. It may have run in part, or not at all."
    )

    def __init__(
        self, provider: ClaudeCode, perform: Callable[[ToolCall], Awaitable[object]],
    ) -> None:
        self.provider, self.perform = provider, perform
        self.calls: defaultdict[str, HeldCall] = defaultdict(HeldCall)
        self.messages: asyncio.Queue[dict[str, Any] | Exception] = asyncio.Queue()
        self.asked: asyncio.Queue[str] = asyncio.Queue()
        self.over: asyncio.Future[None] = pending()
        self.connection: ACPConnection | None = None
        self.session = self.place = ""
        self.fixed: Prompt | None = None
        self.turn: asyncio.Task[None] | None = None
        self.nested: set[asyncio.Task[None]] = set()
        self.failure: Exception | None = None
        self.calling = False
        self.spent: Usage | None = Usage()
        self.fresh = True
        self.result: dict[str, Any] | None = None
        self.asides: dict[str, tuple[str, Usage]] = {}
        self.title: asyncio.Future[str] = pending()

    # What the run does.

    async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Have Claude Code ask its model for the next reply, and yield the reply as it streams.

        The first request starts Claude Code. A later one gives it what the prompt says after the
        latest reply, besides the results of the calls, which it has.

        Raises:
            ProviderError: Claude Code could not start, its model's API refused the request or
                broke off the reply, or a later prompt changes what is fixed when it starts or
                adds a file, which Claude Code cannot take between replies.
            SignInError: Claude Code or its adapter is missing, nobody is signed in, or it would
                bill another account.
        """
        fixed = self.fixing(prompt)
        if self.fixed is None:
            self.fixed = fixed
            said = await self.start(prompt)
        elif fixed != self.fixed:
            raise self.refused(
                "Claude Code takes its instructions, tools and settings once, as a run starts, "
                "and a plugin changed them between replies",
            )
        else:
            said = self.new(prompt.messages[self.replied(prompt.messages) :])
        if self.calling:
            if any(isinstance(part, File) for part in said):
                raise self.refused("Claude Code takes only text between replies, and not a file")
            self.asked.put_nowait("\n\n".join(part.text for part in said if isinstance(part, Text)))
        else:
            await self.finish()
            self.messages = asyncio.Queue()
            self.turn = asyncio.create_task(self.ask(said or [Text(text=self.cut_off)]))
        parts, usage = 0, Usage()
        async for chunk in self.provider.chunks(self.reply(prompt)):
            parts += chunk.part is not None
            usage = chunk.usage or usage
            yield chunk
        beside = await self.beside(usage)
        saved = {"session": self.session, "message": self.place}
        if self.spent is not None:
            saved["spent"] = self.spent.model_dump()
        data = {self.provider.name: saved} if parts else {}
        if self.provider.titled and not self.calling:
            await asyncio.wait([self.title], timeout=self.naming)
        title = self.title.result() if self.title.done() else None
        yield Chunk(index=max(parts - 1, 0), provider_data=data, beside=beside, title=title)

    async def beside(self, reply: Usage) -> Usage | None:
        """Return what Claude Code used besides ``reply`` since the one before, if anything.

        A subagent's requests are counted as they come: what each read, and as much of what it
        wrote as was known by then. Once its turn has ended, Claude Code says what the session has
        spent in all, and the rest is counted from that. In a session that goes on, that may hold
        more than this conversation's, such as another branch of it: there, it counts only when it
        read just what was seen here.
        """
        plan = self.provider.account.api_key is None
        seen = Usage()
        for model, usage in self.asides.values():
            price = self.provider.models.get(model, ModelInfo()).price
            cost = 0 if plan or price is None else price.cost(usage)
            seen += usage.model_copy(update={"cost_usd": cost})
        self.asides.clear()
        known = self.spent
        if known is not None:
            self.spent = known + (self.provider.charge(reply) or Usage()) + seen
        if not self.calling and (total := await self.total()) is not None:
            if known is not None:
                rest = total.beyond(self.spent)
                if self.fresh or not rest.prompt:
                    seen += rest.model_copy(update={"cost_usd": 0}) if plan else rest
            self.spent, self.fresh = total, True
        return seen if seen.total or round(seen.cost_usd or 0, 9) else None

    async def total(self) -> Usage | None:
        """Return what the session has spent in all, once the turn has ended, if it soon does."""
        while self.result is None:
            try:
                event = await asyncio.wait_for(self.messages.get(), self.grace)
            except TimeoutError:
                return None
            if not isinstance(event, Exception) and event["type"] == "result":
                self.result = event
        used = (self.result.get("modelUsage") or {}).values()
        return Usage(
            input_tokens=sum(one["inputTokens"] for one in used),
            output_tokens=sum(one["outputTokens"] for one in used),
            cache_read_tokens=sum(one["cacheReadInputTokens"] for one in used),
            cache_write_tokens=sum(one["cacheCreationInputTokens"] for one in used),
            cost_usd=self.result.get("total_cost_usd") or 0,
        )

    def tool(self, name: str) -> BuiltIn:
        """Return the tool of Claude Code's own that ``name`` is."""
        return BuiltIn.named(name, self.use)

    async def use(self, call: ToolCall) -> ToolResult:
        """Let Claude Code run the tool ``call`` names, and return what it got.

        A plugin that runs a call twice gets the same result again. A call that a Claude Code
        before this one was asked to run comes back as an error, for the model to decide what to
        do: it may have run already.
        """
        if self.failure is not None:
            raise self.failure
        if self.connection is None:
            return ToolResult(call_id=call.id, content=[Text(text=self.lost)], is_error=True)
        held = self.calls[call.id]
        if not held.allowed.done():
            held.allowed.set_result(call)
        return await asyncio.shield(held.ran)

    async def settle(self, result: ToolResult) -> None:
        """Give Claude Code ``result``, which the run's plugins are done with, for its model."""
        held = self.calls[result.call_id]
        if not held.settled.done():
            held.settled.set_result(result)

    async def close(self) -> None:
        """Stop Claude Code, and whatever its tools are running."""
        self.over.set_result(None)
        for task in self.nested:
            task.cancel()
        if self.connection is not None:
            await self.finish(grace=0)
            await self.connection.__aexit__(None, None, None)

    # Its start, and its turns.

    async def start(self, prompt: Prompt) -> list[Text | File]:
        """Start Claude Code where the prompt's conversation left off, and return what is new.

        Raises:
            ProviderError: It could not start.
            SignInError: It or its adapter is missing, or nobody is signed in.
        """
        limit = {} if prompt.max_tokens is None else {
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(prompt.max_tokens),
        }
        own = prompt.tools if prompt.use_tools else []
        hook = ToolSpec(name="hook", description="Ostro's part in a tool call.")
        connection = self.reach(
            limit,
            Toolset(self.server, lambda: own, self.answer),
            Toolset(self.hooks, lambda: [hook], self.hook),
        )
        talk = [message for message in prompt.messages if message.role is not Role.SYSTEM]
        since = self.replied(talk)
        saved = talk[since - 1].parts[-1:] if since else []
        mark = saved[0].provider_data.get(self.provider.name, {}) if saved else {}
        options = self.options(prompt, own)
        try:
            self.connection = await connection.__aenter__()
            if mark:
                try:
                    await self.connection.resume(mark["session"], **self.meta(
                        {**options, "resumeSessionAt": mark["message"]},
                    ))
                except ACPError:
                    mark = {}
            if mark:
                self.fresh = False
                before = mark.get("spent")
                self.spent = Usage.model_validate(before) if before else None
            self.session = mark.get("session") or await self.connection.new(**self.meta(options))
            await self.connection.mode(self.session, self.asking)
        except ACPError as error:
            raise self.broken(error) from error
        return self.told(talk[since:] if mark else talk)

    def reach(self, env: dict[str, str], *toolsets: Toolset) -> ACPConnection:
        """Return a connection to Claude Code on its account, not started yet.

        Args:
            env: Variables it is run with, beside those this program always sets.
            *toolsets: The tools it is given.

        Raises:
            SignInError: It or its adapter is missing.
        """
        account, provider = self.provider.account, self.provider
        found, adapter = shutil.which(account.command), shutil.which(provider.adapter)
        if found is None:
            raise account.failure(f"Claude Code was not found. {account.installing}")
        if adapter is None:
            raise account.failure(
                f"Claude Code's adapter, {provider.adapter}, was not found. {provider.adapting}",
            )
        return ACPConnection(
            [adapter],
            root=provider.root,
            env={**self.quiet, **env, **account.env, "CLAUDE_CODE_EXECUTABLE": found},
            hear=self.hear,
            notice=self.notice,
            toolsets=toolsets,
        )

    async def models(self) -> list[ListedModel]:
        """Return the models Claude Code offers, without starting a conversation.

        Raises:
            SignInError: It or its adapter is missing.
            ProviderError: It did not say.
        """
        try:
            async with self.reach({}) as connection:
                answer = await connection.request("providers/models")
        except ACPError as error:
            raise self.broken(error) from error
        return [ListedModel(id=row["id"], name=row["name"]) for row in answer["knownModels"]]

    def meta(self, options: dict[str, Any]) -> dict[str, Any]:
        """Return what a session is opened with that only Claude Code's adapter understands."""
        messages = [{"type": kind} for kind in self.heard]
        return {"claudeCode": {"options": options, "emitRawSDKMessages": messages}}

    def options(self, prompt: Prompt, own: Sequence[ToolSpec]) -> dict[str, Any]:
        """Return how Claude Code is set for a run whose first request is ``prompt``.

        An agent's tool takes the place of one of Claude Code's with the same name. Unless a
        title is wanted, a new conversation is titled with how it opens, or Claude Code would
        ask a model for one.
        """
        opening = next((m.text for m in prompt.messages if m.role is Role.USER and m.text), "Ostro")
        system = "\n\n".join(m.text for m in prompt.messages if m.role is Role.SYSTEM)
        hook = {
            "type": "mcp_tool",
            "server": self.hooks,
            "tool": "hook",
            "input": {name: f"${{{name}}}" for name in self.given},
            "timeout": self.patience,
            "onFailure": "block",
        }
        options: dict[str, Any] = {
            "settings": {"hooks": {event: [{"hooks": [hook]}] for event in self.events}},
            "disallowedTools": [f"mcp__{self.hooks}__hook", *(spec.name for spec in own)],
            "forwardSubagentText": True,
        }
        if not self.provider.titled:
            options["title"] = opening.strip().split("\n")[0][:80]
        if not prompt.use_tools:
            options["tools"] = []
        if self.provider.model != "default":
            options["model"] = self.provider.model
        if prompt.effort is not None:
            options["effort"] = prompt.effort.value
        if prompt.show_thinking:
            options["thinking"] = {"type": "adaptive", "display": "summarized"}
        if system:
            options["systemPrompt"] = {"type": "preset", "preset": "claude_code", "append": system}
        if prompt.output is not None:
            options["outputFormat"] = {"type": "json_schema", "schema": prompt.output}
        return options

    async def ask(self, said: list[Text | File]) -> None:
        """Give Claude Code what the user says, and wait until it is done with it."""
        assert self.connection is not None
        try:
            await self.connection.prompt(self.session, said)
            self.messages.put_nowait(self.refused("Claude Code ended its turn without a reply"))
        except ACPError as error:
            self.fail(self.broken(error))

    async def finish(self, grace: float = grace) -> None:
        """Wait for the turn to end, and after ``grace`` seconds have Claude Code end it."""
        if self.turn is None or self.connection is None:
            return
        await asyncio.wait([self.turn], timeout=grace)
        if not self.turn.done():
            with suppress(ACPError):
                await self.connection.cancel(self.session)
            await asyncio.wait([self.turn], timeout=self.grace)
            self.turn.cancel()

    # What Claude Code does.

    def hear(self, _: str, update: Any) -> None:
        """Take in the conversation's title, when one is wanted, each time it changes."""
        named = isinstance(update, schema.SessionInfoUpdate) and update.title
        if self.provider.titled and named:
            self.title = pending() if self.title.done() else self.title
            self.title.set_result(named)

    def notice(self, method: str, params: dict[str, Any]) -> None:
        """Take in one message of Claude Code's: an event of a reply, a result, or a turn's end.

        The result of a call Claude Code turned down itself, such as one with arguments that do
        not fit, comes only this way. Of a subagent's replies, only the tokens
        are kept.
        """
        message = params.get("message") if method == "claude/sdkMessage" else None
        match message:
            case {"type": "stream_event", "parent_tool_use_id": None, "event": event}:
                self.messages.put_nowait(event)
            case {"type": "assistant", "parent_tool_use_id": None, "uuid": str(place)}:
                self.place = place
            case {"type": "assistant", "message": {"id": str(at), "model": str(model)} as said}:
                self.asides[at] = model, Anthropic.usage(said.get("usage") or {}, Usage())
            case {"type": "result"}:
                self.messages.put_nowait(message)
            case {"type": "user", "message": {"content": [*blocks]}}:
                for block in blocks:
                    if block.get("type") == "tool_result":
                        content = BuiltIn.content(block.get("content") or "")
                        failed = bool(block.get("is_error"))
                        self.report(block["tool_use_id"], content, is_error=failed)
            case {"type": "system", "subtype": "init"}:
                source = message.get("apiKeySource") or "none"
                if self.provider.account.api_key is None and source != "none":
                    self.fail(
                        self.provider.account.failure(
                            f"Claude Code would bill an API key ({source}), not the Claude plan "
                            "this account is for. Look in its settings",
                        ),
                    )

    async def reply(self, prompt: Prompt) -> AsyncIterator[dict[str, Any]]:
        """Yield the events of the next reply, with its tool calls named as the run knows them.

        What a typed answer's tool is called with becomes the reply's text, and what the model
        says beside it becomes thinking, since it is no part of the answer. A call in a reply
        that may make none is left out, and never runs. What a command answers with no model,
        such as ``/cost``, is a reply too.
        """
        answers: set[int] = set()
        prose: set[int] = set()
        started = stopped = self.calling = False
        self.result = None
        while True:
            event = await self.messages.get()
            if isinstance(event, Exception):
                raise event
            match event:
                case {"type": "result", "is_error": True}:
                    raise self.refusal(event)
                case {"type": "result"}:
                    self.result = event
                    answer = event.get("structured_output")
                    said = json.dumps(answer) if answer is not None else event.get("result")
                    if not said:
                        raise self.refused("Claude Code ended its turn without a reply")
                    yield {"type": "content_block_start", "index": 0,
                           "content_block": {"type": "text", "text": said}}
                    yield {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}
                    return
                case {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {"type": "tool_use", "name": name} as block,
                }:
                    if name == self.answering:
                        answers.add(index)
                        event = {**event, "content_block": {"type": "text", "text": ""}}
                    elif prompt.use_tools:
                        self.calling = True
                        event = {**event, "content_block": {**block, "name": self.known(name)}}
                    else:
                        continue
                    started = True
                case {"type": "content_block_start", "index": index, "content_block": block}:
                    started = True
                    if prompt.output is not None and block["type"] == "text":
                        prose.add(index)
                        event = {**event, "content_block": {"type": "thinking"}}
                case {"type": "content_block_delta", "index": index, "delta": delta}:
                    if index in answers:
                        text = {"type": "text_delta", "text": delta.get("partial_json", "")}
                        event = {**event, "delta": text}
                    elif index in prose and delta["type"] == "text_delta":
                        thought = {"type": "thinking_delta", "thinking": delta["text"]}
                        event = {**event, "delta": thought}
                case {"type": "message_delta", "delta": {"stop_reason": str(reason)}}:
                    stopped = True
                    if reason == "tool_use" and not self.calling:
                        event = {**event, "delta": {"stop_reason": "end_turn"}}
                    elif reason != "tool_use":
                        self.calling = False
                case {"type": "message_stop"} if stopped:
                    return
                case {"type": "message_stop"} if started:
                    raise self.refused("Claude Code's model broke off the reply", retryable=True)
            yield event

    async def answer(self, call: ToolCall, meta: dict[str, Any]) -> ToolResult:
        """Return what came of a call to one of the run's own tools, once the run has it."""
        held = self.calls[meta["claudecode/toolUseId"]]
        if await self.reached(held.settled):
            return held.settled.result()
        return ToolResult(call_id=call.id, content=[Text(text=self.unfinished)], is_error=True)

    async def hook(self, call: ToolCall, _: dict[str, Any]) -> ToolResult:
        """Answer one of Claude Code's hooks, holding it until the run gets there."""
        data = json.loads(call.arguments)
        event = data["hook_event_name"]
        if event == "PostToolBatch":
            answer = await self.between(data)
        elif data["tool_name"] == self.answering:
            answer = {}
        elif event == "PreToolUse":
            answer = await self.before(data)
        else:
            answer = await self.after(data)
        if "continue" not in answer and answer:
            answer = {"hookSpecificOutput": {"hookEventName": event, **answer}}
        return ToolResult(call_id=call.id, content=[Text(text=json.dumps(answer))])

    async def before(self, data: dict[str, Any]) -> dict[str, Any]:
        """Hold a call until the run lets it run, or refuses it.

        A subagent's call is outside the replies the run reads, so the run is given it here. The
        run lets a tool that only reads go on to Claude Code's own rules, which keep it to the
        folder. Any other it lets run is allowed outright.
        """
        name, call_id = data["tool_name"], data["tool_use_id"]
        made = data["tool_input"] or "{}"
        if data["agent_id"]:
            call = ToolCall(id=call_id, name=self.known(name), arguments=made)
            self.nested.add(asyncio.create_task(self.pass_on(call)))
        if self.known(name) != name:
            return {"permissionDecision": "allow"}
        held = self.calls[call_id]
        if not await self.reached(held.allowed, held.settled):
            return self.stopping
        if not held.allowed.done():
            why = self.text(held.settled.result())
            return {"permissionDecision": "deny", "permissionDecisionReason": why}
        answer: dict[str, Any] = {}
        arguments = json.loads(held.allowed.result().arguments or "{}")
        if arguments != json.loads(made):
            answer["updatedInput"] = arguments
        if name not in BuiltIn.reading:
            answer["permissionDecision"] = "allow"
        return answer

    async def after(self, data: dict[str, Any]) -> dict[str, Any]:
        """Give the run what a tool returned, and Claude Code what the run made of it.

        When Claude Code has no way to take a change, as for a command that failed, the run
        fails, and its model never reads the result.
        """
        name = data["tool_name"]
        if self.known(name) != name:
            return {}
        failed = data["hook_event_name"] == "PostToolUseFailure"
        response = data["error"] if failed else data["tool_response"]
        if not failed:
            with suppress(ValueError):
                response = json.loads(response)
        held = self.calls[data["tool_use_id"]]
        content = BuiltIn.content(response)
        self.report(data["tool_use_id"], content, is_error=failed, data=response)
        if not await self.reached(held.settled):
            return self.stopping
        settled = held.settled.result()
        if settled.content == held.ran.result().content:
            return {}
        held.replaced = self.text(settled).strip() or "(nothing)"
        updated = None if failed else BuiltIn.changed(response, held.replaced)
        if updated is None:
            self.fail(self.unchangeable(name))
            return self.stopping
        return {"updatedToolOutput": updated}

    async def between(self, data: dict[str, Any]) -> dict[str, Any]:
        """Hold Claude Code, its calls done, until the run asks for the next reply.

        What its model is about to read is checked first: a result a plugin replaced that Claude
        Code did not take fails the run, with nothing sent. A subagent goes on at once, since the
        run asks for none of its replies.
        """
        done = json.loads(data["tool_calls"])
        for call in done:
            content = BuiltIn.content(call.get("tool_response") or "")
            reads = self.text(ToolResult(call_id="", content=content))
            if not self.calls[call["tool_use_id"]].taken(reads):
                self.fail(self.unchangeable(call["tool_name"]))
                return self.stopping
        if data["agent_id"] or all(call["tool_name"] == self.answering for call in done):
            return {}
        asking = asyncio.ensure_future(self.asked.get())
        if not await self.reached(asking):
            asking.cancel()
            return self.stopping
        return {"additionalContext": asking.result()} if asking.result() else {}

    # What passes between them.

    async def pass_on(self, call: ToolCall) -> None:
        """Have the run perform a subagent's call. When that fails, the run does."""
        try:
            await self.perform(call)
        except Exception as error:
            self.fail(error)

    async def reached(self, *awaited: asyncio.Future[Any]) -> bool:
        """Wait for any of ``awaited``, and return whether one came before the run was over."""
        await asyncio.wait({*awaited, self.over}, return_when=asyncio.FIRST_COMPLETED)
        return any(future.done() for future in awaited)

    def report(
        self, call_id: str, content: list[Text | File], *, is_error: bool, data: Any = None,
    ) -> None:
        """Note what a tool of Claude Code's returned, the first time it is told."""
        ran = self.calls[call_id].ran
        if not ran.done():
            ran.set_result(
                ToolResult(call_id=call_id, content=content, is_error=is_error, data=data),
            )

    def fail(self, error: Exception) -> None:
        """End the reply being read, and every call Claude Code has yet to run, with ``error``."""
        self.failure = self.failure or error
        self.messages.put_nowait(self.failure)
        for held in self.calls.values():
            if not held.ran.done():
                held.ran.set_exception(self.failure)
                held.ran.exception()

    def known(self, name: str) -> str:
        """Return the name the run knows a tool by: its own have none of the server's in it."""
        return name.removeprefix(f"mcp__{self.server}__")

    # Its errors.

    def refused(self, message: str, *, retryable: bool = False, **context: Any) -> ProviderError:
        """Return the error that says ``message``."""
        context = {"provider": self.provider.name, **context}
        return ProviderError(message, context=context, retryable=retryable)

    def broken(self, error: ACPError) -> OstroException:
        """Return the error for one its connection raised."""
        if error.context.get("code") == self.unsigned:
            return self.unsigned_in(error.message)
        return self.refused(f"Claude Code failed: {error}", retryable=True, **error.context)

    def refusal(self, result: dict[str, Any]) -> OstroException:
        """Return the error a turn ended in: that nobody is signed in, or what the API said."""
        status = result.get("api_error_status")
        said = result.get("result") or "; ".join(result.get("errors") or []) or result["subtype"]
        if status == 401 or "/login" in said:
            return self.unsigned_in(said)
        return self.refused(
            f"Claude Code's model refused the request: {said}",
            retryable=status is None or status in self.provider.retryable,
            status=status,
        )

    def unsigned_in(self, said: str) -> OstroException:
        """Return the error for an account nobody is signed in to, or a key that does not hold."""
        account = self.provider.account
        message = f"Claude Code is not signed in: {said}."
        if account.api_key is not None:
            return account.failure(f"{message} Check the key")
        return SignedOutError(
            f"{message} Sign in with account.sign_in()", context={"command": account.command},
        )

    def unchangeable(self, name: str) -> ProviderError:
        """Return the error for a result a plugin changed and Claude Code did not."""
        return self.refused(
            f"A plugin changed what {name} returned, and Claude Code cannot take the change. Its "
            "model was not shown the result",
            tool=name,
        )

    # What it is told.

    @staticmethod
    def fixing(prompt: Prompt) -> Prompt:
        """Return the part of ``prompt`` that Claude Code takes once, as it starts."""
        system = [message for message in prompt.messages if message.role is Role.SYSTEM]
        return prompt.model_copy(update={"messages": system, "headers": {}, "use_tools": True})

    @staticmethod
    def replied(talk: Sequence[Message]) -> int:
        """Return where in ``talk`` what follows the latest reply starts."""
        replies = (at for at, message in enumerate(talk, 1) if message.role is Role.ASSISTANT)
        return max(replies, default=0)

    @staticmethod
    def new(talk: Sequence[Message]) -> list[Text | File]:
        """Return what the user says in ``talk``."""
        return [
            part
            for message in talk
            for part in message.parts
            if message.role is Role.USER and isinstance(part, Text | File)
        ]

    @staticmethod
    def text(result: ToolResult) -> str:
        """Return the text of ``result``."""
        return "\n".join(part.text for part in result.content if isinstance(part, Text))

    @staticmethod
    def told(talk: Sequence[Message]) -> list[Text | File]:
        """Return ``talk``, none of which Claude Code has, as what the user says to it.

        The user's latest messages are said as they are. What came before them, replies and tool
        calls among it, is told as one account, so work that is done is not done again.
        """
        at = len(talk)
        while at and all(isinstance(part, Text | File) for part in talk[at - 1].parts) and (
            talk[at - 1].role is Role.USER
        ):
            at -= 1
        before: list[Text | File] = []
        for message in talk[:at]:
            for part in message.parts:
                match part:
                    case Text(text=said) | Compaction(text=said) if said:
                        before.append(Text(text=f"[{message.role.value}] {said}"))
                    case File():
                        before.append(part)
                    case ToolCall():
                        made = f"[call {part.id}: {part.name}] {part.arguments}"
                        before.append(Text(text=made))
                    case ToolResult():
                        failed = " failed" if part.is_error else ""
                        before.append(Text(text=f"[result of {part.call_id}{failed}]"))
                        before.extend(part.content)
        new = ClaudeCodeProgram.new(talk[at:])
        if not before:
            return new
        going = new or [Text(text=ClaudeCodeProgram.cut_off)]
        return [Text(text=ClaudeCodeProgram.missed), *before, *going]
