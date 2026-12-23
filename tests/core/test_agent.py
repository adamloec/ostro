"""The agent, driven offline by a scripted provider and live by recorded runs.

The weather tools make a task that takes two steps: a city's id must be
looked up before its forecast can be asked for.
"""

import asyncio
import json
import os
import re
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any, ClassVar

import pytest
from pydantic import BaseModel, Field

from ostro import (
    Agent,
    BasePlugin,
    Chunk,
    Compaction,
    Context,
    ContextRead,
    File,
    ListInstructions,
    ListSkills,
    ListTools,
    Message,
    Role,
    Run,
    RunTool,
    Skill,
    StopReason,
    Text,
    Thinking,
    ToolCall,
    ToolCallEnded,
    ToolResult,
    Usage,
    tool,
)
from ostro.lib.exceptions import ConflictError, LimitError, OutputError
from ostro.lib.schema import PromptSchema
from ostro.providers import (
    Anthropic,
    BaseProvider,
    Capability,
    Effort,
    OpenAI,
    Price,
    Prompt,
    Settings,
)
from ostro.storage import MemoryLedger, MemoryStore
from ostro.testing import Scripted, answering, calling


class Compacting(Scripted):
    """A scripted provider that sums a conversation up itself."""

    capabilities: ClassVar[frozenset[Capability]] = frozenset({Capability.COMPACTION})


@tool
async def city_id(name: Annotated[str, Field(description="The city's name.")]) -> str:
    """Look up a city's id by its name."""
    return "city_042" if name.lower() == "paris" else "unknown"


@tool
async def forecast(city: Annotated[str, Field(description="The id city_id returned.")]) -> str:
    """Get a city's forecast by the id city_id returns."""
    if city != "city_042":
        raise ValueError(f"No city has the id {city}")
    return "18C and sunny"


@tool
async def logbook() -> str:
    """Read the whole logbook."""
    return "".join(str(index % 10) for index in range(30))


@tool(result_chars=5)
async def headline() -> str:
    """Read the logbook's headline."""
    return "".join(str(index % 10) for index in range(30))


class Report(BaseModel):
    city: str = Field(description="The city's name.")
    celsius: int = Field(description="The temperature in degrees Celsius.")
    sky: str = Field(description="The sky in a word or two, such as sunny.")


class CityTools(BasePlugin):
    async def apply(self, ctx: Context) -> None:
        ctx.on(ListTools, ListTools.offering(city_id))


async def refuse(event: RunTool, proceed) -> ToolResult:
    return ToolResult(call_id=event.call.id, content=[Text(text="denied")], is_error=True)


async def admins_only(event: RunTool, proceed) -> ToolResult:
    if "admin" in event.run.agent.scopes:
        return await proceed(event)
    return ToolResult(call_id=event.call.id, content=[Text(text="admins only")], is_error=True)


@pytest.fixture
def weather():
    """Return a function making a weather agent on a provider scripted with ``replies``."""

    def make(*replies: Message, **fields: Any) -> tuple[Agent, Scripted]:
        provider = Scripted(replies=list(replies))
        settings = {"tools": [city_id, forecast], **fields}
        return Agent(provider=provider, **settings), provider

    return make


async def test_an_agent_runs_tools_until_the_model_answers(weather):
    agent, provider = weather(
        calling(ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')),
        calling(ToolCall(id="2", name="forecast", arguments='{"city": "city_042"}')),
        answering("It is 18C and sunny in Paris."),
    )

    run = await agent.run("What is the forecast in Paris?")

    assert [message.role for message in run.added] == [Role.USER, Role.ASSISTANT] * 3
    assert run.added[2].parts == [ToolResult(call_id="1", content=[Text(text="city_042")])]
    assert run.added[4].parts == [ToolResult(call_id="2", content=[Text(text="18C and sunny")])]
    assert run.text == "It is 18C and sunny in Paris."
    assert provider.prompts[2].messages == run.added[:5]
    assert [spec.name for spec in provider.prompts[0].tools] == ["city_id", "forecast"]


class Slow(Scripted):
    """Streams the first piece of a reply it never finishes, then waits to be stopped."""

    closed: bool = False

    async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Stream a thought and the start of an answer, and hang."""
        try:
            yield Chunk(index=0, part=Thinking(text="Hmm."))
            yield Chunk(index=1, part=Text(text="Paris is"), usage=Usage(input_tokens=9))
            await asyncio.Event().wait()
        finally:
            self.closed = True


class Program(Scripted):
    """Answers only in a run it is open for, and notes what it saw of each."""

    seen: list[str] = []

    @asynccontextmanager
    async def opened(
        self, run: Run[Any],
    ) -> AsyncGenerator[Callable[[Prompt], AsyncGenerator[Chunk]]]:
        """Listen to the run's calls until it ends, and answer it alone."""

        async def ended(event: ToolCallEnded) -> None:
            self.seen.append(f"{event.call.name} ended")

        self.seen.append(f"opened with {len(run.tools)} tools")
        run.context.on(ToolCallEnded, ended)
        try:
            yield super().stream
        finally:
            self.seen.append("closed")

    async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Refuse to answer outside a run."""
        raise AssertionError("It was asked outside the run it is open for")
        yield


async def test_a_provider_is_open_from_before_a_runs_tools_are_listed_until_it_ends(
    kernel, weather,
):
    agent, _ = weather()
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    program = Program(replies=[calling(looking), answering("It is city_042.")])
    asking = agent.model_copy(update={"provider": program})

    first = await asking.run("Find Paris.", kernel=kernel)

    assert first.text == "It is city_042."
    assert program.seen == ["opened with 0 tools", "city_id ended", "closed"]

    program.seen.clear()
    program.replies.append(calling(looking))
    with pytest.raises(IndexError):
        await asking.run("And again?", kernel=kernel)
    assert program.seen == ["opened with 0 tools", "city_id ended", "closed"]

    program.seen.clear()
    await asking.preview("What would you send?", kernel=kernel)
    assert program.seen == ["opened with 0 tools", "closed"]


async def test_a_run_stopped_mid_reply_keeps_the_text_it_had_and_can_go_on(weather):
    agent, _ = weather()
    slow, store = Slow(), MemoryStore()
    stopping = agent.model_copy(update={"provider": slow, "store": store})
    run = stopping.stream("Find Paris.", session="ada")
    pieces = []

    async for piece in run:
        pieces.append(piece)
        if isinstance(piece, Text):
            asyncio.get_running_loop().call_later(0.01, run.stop)

    assert pieces == [Thinking(text="Hmm."), Text(text="Paris is")]
    assert run.stopped and slow.closed and not hasattr(run, "output")
    reply = run.added[-1]
    assert reply.parts == [Text(text="Paris is")] and reply.stop is StopReason.STOPPED
    assert reply.usage == Usage(input_tokens=9)
    assert store.sessions["ada"] == run.added

    provider = Scripted(replies=[answering("It is city_042.")])
    later = await stopping.model_copy(update={"provider": provider}).run("Go on.", session="ada")
    assert later.text == "It is city_042."
    assert provider.prompts[0].messages == [*run.added, Agent.asking("Go on.")]


async def test_a_run_stopped_by_what_reads_it_yields_no_more_and_closes_the_reply(weather):
    class Endless(Slow):
        """Streams words without ever pausing."""

        async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
            """Stream words forever."""
            try:
                yield Chunk(index=0, part=Text(text="and"))
                while True:
                    yield Chunk(index=0, text=" on")
            finally:
                self.closed = True

    endless = Endless()
    run = Agent(provider=endless).stream("Go on.")
    pieces = []

    async for piece in run:
        pieces.append(piece)
        if len(pieces) == 3:
            run.stop()

    assert len(pieces) == 3 and run.text == "and on on"
    assert run.added[-1].stop is StopReason.STOPPED and endless.closed


async def test_a_run_stopped_in_its_tools_cancels_them_and_answers_every_call(
    kernel, weather,
):
    ended, heard = [], []

    async def note(event: ToolCallEnded) -> None:
        heard.append(event.result)

    kernel.root.on(ToolCallEnded, note)

    @tool
    async def dig(site: str) -> str:
        """Dig at a site: forever at any but the first."""
        try:
            if site == "first":
                return "Found a coin."
            run.stop()
            await asyncio.Event().wait()
            return "Never."
        finally:
            ended.append(site)

    calls = [
        ToolCall(id=site, name="dig", arguments=json.dumps({"site": site}))
        for site in ("first", "second")
    ]
    agent, provider = weather(calling(*calls), tools=[dig])

    run = agent.stream("Dig.", kernel=kernel)
    pieces = [piece async for piece in run]

    done, unfinished = run.added[-1].parts
    assert done == ToolResult(call_id="first", content=[Text(text="Found a coin.")])
    assert isinstance(unfinished, ToolResult) and unfinished.is_error
    assert unfinished.content == [Text(text=run.unfinished)]
    assert pieces[-2:] == [done, unfinished] and ended == ["first", "second"]
    assert heard == [done, unfinished]
    assert run.stopped and len(provider.prompts) == 1


async def test_a_run_stopped_before_or_after_its_work_starts_nothing_and_changes_nothing(weather):
    agent, provider = weather(answering("Hello."))

    early = agent.stream("Hi.")
    early.stop()
    assert [piece async for piece in early] == [] and provider.prompts == []
    assert early.added == [Agent.asking("Hi.")]

    done = await agent.run("Hi.")
    done.stop()
    assert done.output == "Hello."


def said(text: str) -> Message:
    return Message(role=Role.USER, parts=[Text(text=text)])


async def test_a_message_sent_as_tools_run_is_read_with_their_results(weather):
    @tool
    async def dig(site: str) -> str:
        """Dig at a site."""
        assert run.send("Also dig in Oslo.") and run.send("And in Rome.")
        return f"Found a coin in {site}."

    digging = calling(ToolCall(id="1", name="dig", arguments='{"site": "Paris"}'))
    agent, provider = weather(digging, answering("A coin."), tools=[dig], store=MemoryStore())

    run = agent.stream("Dig in Paris.", session="ada")
    pieces = [piece async for piece in run]

    results, *sent = provider.prompts[1].messages[-3:]
    assert results.parts == [ToolResult(call_id="1", content=[Text(text="Found a coin in Paris.")])]
    assert sent == [said("Also dig in Oslo."), said("And in Rome.")]
    assert len(provider.prompts) == 2 and run.output == "A coin."
    assert not any(isinstance(piece, Text) and "Oslo" in piece.text for piece in pieces)
    assert agent.store.sessions["ada"] == run.added


async def test_a_message_sent_as_the_run_answers_is_answered_too(weather):
    agent, provider = weather(answering("Sunny."), answering("Rainy."))
    run = agent.stream("How is Paris?")
    sent = False

    async for _ in run:
        if not sent:
            sent = run.send([Text(text="And Oslo?")])

    assert provider.prompts[1].messages[-2:] == [run.added[1], said("And Oslo?")]
    assert [message.text for message in run.added] == [
        "How is Paris?", "Sunny.", "And Oslo?", "Rainy.",
    ]
    assert run.output == run.text == "Rainy."


async def test_a_message_sent_before_the_run_starts_joins_its_first_request(weather):
    agent, provider = weather(answering("Both are sunny."))

    run = agent.stream("How is Paris?")
    run.send("And Oslo?")
    async for _ in run:
        pass

    assert provider.prompts[0].messages == [Agent.asking("How is Paris?"), said("And Oslo?")]


async def test_a_run_that_is_over_takes_no_message(weather):
    agent, _ = weather(answering("Sunny."))
    done = await agent.run("How is Paris?")
    stopped = agent.stream("How is Paris?")
    stopped.stop()
    failed = agent.stream("How is Paris?")
    with pytest.raises(IndexError):
        [piece async for piece in failed]

    taken = [run.send("And Oslo?") for run in (done, stopped, failed)]

    assert taken == [False, False, False]
    assert done.text == "Sunny." and len(done.added) == 2


async def test_a_message_sent_too_late_to_answer_is_kept_for_the_next_run(weather):
    agent, provider = weather(
        answering("Sunny."), answering("Rainy."), max_turns=1, store=MemoryStore(),
    )
    run = agent.stream("How is Paris?", session="ada")
    async for _ in run:
        if not run.sent:
            run.send("And Oslo?")

    assert len(provider.prompts) == 1 and run.output == run.text == "Sunny."
    assert run.added[-1].text == "And Oslo?"

    later = await agent.run(None, session="ada")

    assert provider.prompts[1].messages[:3] == run.added
    assert later.output == "Rainy."


async def test_a_run_stopped_before_it_reads_a_message_keeps_it(weather):
    agent, _ = weather()
    stopping = agent.model_copy(update={"provider": Slow(), "store": MemoryStore()})
    run = stopping.stream("Find Paris.", session="ada")

    async for piece in run:
        if isinstance(piece, Text):
            run.send("And Oslo.")
            run.stop()

    assert [message.text for message in run.added] == ["Find Paris.", "Paris is", "And Oslo."]
    assert run.text == "Paris is" and not hasattr(run, "output")
    assert stopping.store.sessions["ada"] == run.added


async def test_a_message_sent_as_the_conversation_is_summed_up_is_not_summed_up_with_it(weather):
    looking = calling(ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}'))
    looking.usage = Usage(input_tokens=200)

    def write(prompt: Prompt) -> Message:
        if prompt.messages[-1].text == Agent.summarizing:
            run.send("And Oslo?")
            return answering("Paris is city_042.")
        return looking if len(prompt.messages) == 1 else answering("Done.")

    provider = Scripted(reply=write)
    agent = Agent(provider=provider, tools=[city_id], compact_at_tokens=150)

    run = agent.stream("Find Paris.")
    async for _ in run:
        pass

    summary, sent = provider.prompts[2].messages
    assert summary.summary and sent == said("And Oslo?")


async def test_a_prompt_holds_text_and_files_and_its_session_keeps_them(weather):
    agent, provider = weather(answering("A cat."), answering("Tabby."))
    keeper = agent.model_copy(update={"store": MemoryStore()})
    picture = File(media_type="image/png", data=b"\x89PNG")

    await keeper.run([Text(text="What is this?"), picture], session="ada")
    await keeper.run("Which kind?", session="ada")

    asked = Message(role=Role.USER, parts=[Text(text="What is this?"), picture], starts_run=True)
    assert provider.prompts[0].messages == [asked]
    assert provider.prompts[1].messages[0] == asked


async def test_linked_files_are_loaded_for_each_request_and_kept_as_links(weather):
    @tool
    async def scan() -> list[Text | File]:
        """Scan a page."""
        return [Text(text="Scanned."), File(media_type="image/png", url="doc:page")]

    loaded = []

    async def load(file: File) -> File | Text:
        loaded.append(file.url)
        if file.url == "doc:gone":
            return Text(text="notes.txt is gone.")
        return file.model_copy(update={"url": None, "data": f"bytes of {file.url}".encode()})

    calls = calling(ToolCall(id="1", name="scan", arguments="{}"))
    agent, provider = weather(calls, answering("Done."), tools=[scan], load_file=load)
    invoice = File(media_type="application/pdf", url="doc:invoice", name="invoice.pdf")
    gone = File(media_type="text/plain", url="doc:gone")
    asked = [Text(text="Pay this."), invoice, gone, invoice]

    run = await agent.run(asked)

    sent = invoice.model_copy(update={"url": None, "data": b"bytes of doc:invoice"})
    missing = Text(text="notes.txt is gone.")
    assert provider.prompts[0].messages[0].parts == [Text(text="Pay this."), sent, missing, sent]
    (scanned,) = provider.prompts[1].messages[-1].parts
    assert isinstance(scanned, ToolResult) and scanned.content == [
        Text(text="Scanned."), File(media_type="image/png", data=b"bytes of doc:page"),
    ]
    assert run.added[0].parts == asked
    assert [file.url for message in run.added for file in message.links.values()] == [
        "doc:invoice", "doc:gone", "doc:page",
    ]
    first = ["doc:invoice", "doc:gone"]
    assert loaded == [*first, *first, "doc:page"]


async def test_a_stream_yields_each_piece_as_it_happens(weather):
    thinking = Thinking(text="Find the id.")
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    agent, _ = weather(
        Message(role=Role.ASSISTANT, parts=[thinking, looking], stop=StopReason.TOOL_CALLS),
        answering("Sunny."),
    )

    stream = agent.stream("Is it sunny in Paris?")
    pieces = [piece async for piece in stream]

    assert pieces == [
        Thinking(text="F"),
        Thinking(text="ind the id."),
        looking,
        ToolResult(call_id="1", content=[Text(text="city_042")]),
        Text(text="S"),
        Text(text="unny."),
    ]
    assert stream.text == "Sunny."
    assert stream.added[1].parts == [thinking, looking]


async def test_calls_in_one_reply_answer_together_in_one_message(weather):
    agent, _ = weather(
        calling(
            ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}'),
            ToolCall(id="2", name="city_id", arguments='{"name": "Oslo"}'),
        ),
        answering("Done."),
    )

    run = await agent.run("Find both cities.")

    assert run.added[2].parts == [
        ToolResult(call_id="1", content=[Text(text="city_042")]),
        ToolResult(call_id="2", content=[Text(text="unknown")]),
    ]


async def test_a_tool_that_runs_alone_waits_for_the_calls_before_it_and_holds_up_the_rest():
    happened: list[str] = []

    async def note(name: str) -> str:
        happened.append(f"{name} starts")
        await asyncio.sleep(0.01)
        happened.append(f"{name} ends")
        return name

    @tool
    async def look(name: str) -> str:
        """Look at something."""
        return await note(name)

    @tool(runs_alone=True)
    async def change(name: str) -> str:
        """Change something."""
        return await note(name)

    sent = [("look", "a"), ("look", "b"), ("change", "c"), ("change", "d"), ("look", "e")]
    calls = [
        ToolCall(id=name, name=used, arguments=json.dumps({"name": name})) for used, name in sent
    ]
    provider = Scripted(replies=[calling(*calls), answering("Done.")])

    run = await Agent(provider=provider, tools=[look, change]).run("Go.")

    assert happened == [
        "a starts", "b starts", "a ends", "b ends",
        "c starts", "c ends", "d starts", "d ends",
        "e starts", "e ends",
    ]
    assert [part.call_id for part in run.added[2].parts] == ["a", "b", "c", "d", "e"]


async def test_bad_calls_come_back_as_errors_and_the_run_goes_on(weather):
    agent, _ = weather(
        calling(
            ToolCall(id="1", name="radar", arguments="{}"),
            ToolCall(id="2", name="city_id", arguments='{"nam'),
            ToolCall(id="3", name="forecast", arguments='{"city": "city_999"}'),
        ),
        answering("I could not find it."),
    )

    run = await agent.run("What is the forecast in Paris?")

    results = run.added[2].parts
    assert all(isinstance(result, ToolResult) and result.is_error for result in results)
    assert results[2].content == [Text(text="ValueError: No city has the id city_999")]
    assert run.added[-1].stop is StopReason.END_TURN


async def test_the_last_turn_asks_for_the_answer_with_tools_off(weather):
    looking = calling(ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}'))
    answer = answering("Paris is city_042; no forecast yet.")
    agent, provider = weather(looking, answer, max_turns=2)

    run = await agent.run("What is the forecast in Paris?")

    first, last = provider.prompts
    assert first.use_tools and not last.use_tools
    assert last.messages[-1].text == agent.wrapping_up
    assert run.text == "Paris is city_042; no forecast yet."


async def test_a_run_ends_at_max_turns_even_if_the_model_calls_tools_anyway(weather):
    looking = calling(ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}'))
    agent, _ = weather(looking, looking, max_turns=2)

    run = await agent.run("What is the forecast in Paris?")

    assert len(run.added) == 5
    assert run.added[-1].role is Role.USER
    assert run.text == ""


async def test_a_run_goes_on_from_history_and_counts_only_its_own_usage(weather):
    agent, provider = weather(
        answering("Hello.", Usage(input_tokens=10, output_tokens=2)),
        answering("Hello again.", Usage(input_tokens=14, output_tokens=3)),
    )

    first = await agent.run("Hi.")
    second = await agent.run("Hi again.", history=first.messages)

    assert provider.prompts[1].messages == [*first.messages, Agent.asking("Hi again.")]
    assert second.messages == [*first.messages, *second.added]
    assert second.usage == Usage(input_tokens=14, output_tokens=3)


async def test_a_wrapper_on_run_tool_sees_who_the_agent_runs_for(kernel, weather):
    looking = calling(ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}'))
    admins, _ = weather(looking, answering("Ok."), scopes=["ada", "admin"])
    viewers, _ = weather(looking, answering("Ok."), scopes=["bob", "viewer"])
    kernel.root.on(RunTool, admins_only)

    allowed = await admins.run("Find Paris.", kernel=kernel)
    refused = await viewers.run("Find Paris.", kernel=kernel)

    assert allowed.added[2].parts == [ToolResult(call_id="1", content=[Text(text="city_042")])]
    assert refused.added[2].parts[0].is_error


async def test_without_an_output_type_the_answer_is_its_text(weather):
    agent, provider = weather(answering("Sunny."))

    run = await agent.run("Is it sunny?")

    assert run.output == "Sunny."
    assert provider.prompts[0].output is None


async def test_an_output_type_asks_for_its_schema_and_parses_the_answer(weather):
    agent, provider = weather(answering('{"city": "Paris", "celsius": 18, "sky": "sunny"}'))
    reporter = agent.model_copy(update={"output": Report})

    run = await reporter.run("Report on Paris.")

    assert run.output == Report(city="Paris", celsius=18, sky="sunny")
    schema = provider.prompts[0].output
    assert schema == Report.model_json_schema(schema_generator=PromptSchema)
    assert schema is not None and "title" not in schema
    assert "title" not in schema["properties"]["city"]


async def test_an_answer_that_does_not_fit_goes_back_with_the_error(weather):
    agent, provider = weather(
        answering('{"city": "Paris", "celsius": "warm"}'),
        answering('{"city": "Paris", "celsius": 18, "sky": "sunny"}'),
    )
    reporter = agent.model_copy(update={"output": Report})

    run = await reporter.run("Report on Paris.")

    correction = provider.prompts[1].messages[-1]
    assert run.output.celsius == 18
    assert correction.role is Role.USER
    assert "does not fit the output schema" in run.added[2].parts[0].text
    assert "celsius" in correction.parts[0].text


async def test_a_json_schema_gives_the_answer_as_plain_json_held_to_every_rule(weather):
    schema = {
        "type": "object",
        "properties": {"city": {"type": "string"}, "celsius": {"type": "integer"}},
        "required": ["city"],
        "if": {"required": ["celsius"]},
        "then": {"required": ["unit"]},
    }
    agent, provider = weather(
        answering('{"city": 4, "celsius": 18}'),
        answering('{"city": "Paris", "celsius": 18, "unit": "C"}'),
        output=schema,
    )

    run = await agent.run("Report on Paris.")

    assert run.output == {"city": "Paris", "celsius": 18, "unit": "C"}
    assert provider.prompts[0].output == schema
    said = provider.prompts[1].messages[-1].text
    assert "$.city: 4 is not of type 'string'" in said
    assert "$: 'unit' is a required property" in said


async def test_a_schema_no_answer_fits_is_named_and_one_that_is_no_schema_is_refused(weather):
    agent, _ = weather(answering("[]"), output={"title": "Forecast", "type": "object"}, max_turns=1)

    with pytest.raises(OutputError, match="No answer fit Forecast within 1 turns"):
        await agent.run("Report on Paris.")
    with pytest.raises(ValueError, match="Not a JSON schema"):
        weather(output={"type": "objekt"})


def test_a_schema_that_points_to_another_document_reads_none(weather, monkeypatch):
    def reached(*arguments: object, **options: object) -> None:
        raise AssertionError("A schema opened a link")

    monkeypatch.setattr("urllib.request.urlopen", reached)
    agent, _ = weather(output={"$ref": "http://169.254.169.254/latest"})

    with pytest.raises(Exception, match="169.254.169.254") as refused:
        agent.answer("{}")
    assert not isinstance(refused.value, AssertionError)


async def test_no_fitting_answer_within_max_turns_raises(weather):
    agent, _ = weather(answering("Warm."), answering("Still warm."), max_turns=2)
    reporter = agent.model_copy(update={"output": Report})

    with pytest.raises(OutputError, match="No answer fit Report within 2 turns"):
        await reporter.run("Report on Paris.")


async def test_a_session_goes_on_from_what_its_store_holds(weather):
    agent, provider = weather(answering("Hello."), answering("Hello again."))
    keeper = agent.model_copy(update={"store": MemoryStore()})

    first = await keeper.run("Hi.", session="ada")
    second = await keeper.run("Hi again.", session="ada")

    assert second.history == first.added
    assert provider.prompts[1].messages == [*first.added, Agent.asking("Hi again.")]
    assert await keeper.store.load("ada") == second.messages


async def test_each_message_is_kept_as_soon_as_it_completes(weather):
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    agent, _ = weather(calling(looking), answering("Ok."))
    store = MemoryStore()
    keeper = agent.model_copy(update={"store": store})
    kept_when_called: list[Message] = []

    async for piece in keeper.stream("Find Paris.", session="ada"):
        if isinstance(piece, ToolCall):
            kept_when_called = await store.load("ada")

    assert [message.role for message in kept_when_called] == [Role.USER, Role.ASSISTANT]
    assert len(await store.load("ada")) == 4


async def test_a_session_needs_a_store_and_takes_no_history(weather):
    agent, _ = weather(answering("Ok."))
    keeper = agent.model_copy(update={"store": MemoryStore()})

    with pytest.raises(ValueError, match="needs an agent with a store"):
        agent.stream("Hi.", session="ada")
    with pytest.raises(ValueError, match="takes no history"):
        keeper.stream("Hi.", session="ada", history=[Agent.asking("Before.")])


async def test_a_run_whose_session_another_run_wrote_to_stops_and_the_session_stays_whole(weather):
    agent, _ = weather(answering("Hello."))
    keeper = agent.model_copy(update={"store": MemoryStore()})

    run = keeper.stream("Hi.", session="ada")
    await anext(run.parts)
    await keeper.store.append("ada", [Agent.asking("Me too.")], at=1)

    with pytest.raises(ConflictError, match="Another run wrote to session ada"):
        async for _ in run:
            pass
    assert [message.text for message in keeper.store.sessions["ada"]] == ["Hi.", "Me too."]


async def test_a_run_with_no_prompt_goes_on_counting_turns_and_tokens_since_its_prompt(weather):
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    asked = calling(looking).model_copy(update={"usage": Usage(input_tokens=90, output_tokens=10)})
    result = ToolResult(call_id="1", content=[Text(text="city_042")])
    found = Message(role=Role.USER, parts=[result])
    earlier = [
        Agent.asking("Hi."),
        answering("Hello.", Usage(input_tokens=5_000)),
        Agent.asking("Find Paris."),
        asked,
        found,
    ]
    answer = answering("Paris is city_042.", Usage(input_tokens=40, output_tokens=20))
    agent, provider = weather(answer, max_turns=2, token_budget=150)

    with pytest.raises(ValueError, match="no prompt goes on from a history or a session"):
        agent.stream(None)
    with pytest.raises(LimitError, match="used 160 tokens, past its budget of 150"):
        await agent.run(None, history=earlier)

    (request,) = provider.prompts
    assert request.messages[:-1] == earlier
    assert request.messages[-1].text == agent.wrapping_up and not request.use_tools


async def test_a_run_past_its_token_budget_stops(weather):
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    costly = Message(
        role=Role.ASSISTANT,
        parts=[looking],
        stop=StopReason.TOOL_CALLS,
        usage=Usage(input_tokens=900, output_tokens=200),
    )
    agent, _ = weather(costly, answering("Ok."), token_budget=1_000)

    with pytest.raises(LimitError, match="used 1100 tokens, past its budget of 1000"):
        await agent.run("Find Paris.")


async def test_an_agents_settings_go_with_every_request(weather):
    settings = Settings(effort=Effort.LOW, max_tokens=500, temperature=0.1, cache=True)
    agent, provider = weather(answering("Hi."), settings=settings)

    await agent.run("Hello.")

    sent = provider.prompts[0]
    assert (sent.effort, sent.max_tokens, sent.temperature, sent.cache) == (
        Effort.LOW, 500, 0.1, True,
    )


async def test_each_reply_carries_its_cost_and_the_run_sums_them():
    looking = calling(ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}'))
    looking.usage = Usage(input_tokens=1_000, output_tokens=100)
    answer = answering("Paris is city_042.", Usage(input_tokens=2_000, output_tokens=50))
    provider = Scripted(replies=[looking, answer], price=Price(input=1, output=10))
    agent = Agent(provider=provider, tools=[city_id])

    run = await agent.run("Find Paris.")

    assert run.added[1].usage == Usage(input_tokens=1_000, output_tokens=100, cost_usd=0.002)
    assert run.usage.cost_usd == pytest.approx(0.0045)


async def test_a_run_past_its_cost_budget_stops():
    looking = calling(ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}'))
    looking.usage = Usage(input_tokens=1_000, output_tokens=200_000)
    provider = Scripted(replies=[looking, answering("Ok.")], price=Price(input=1, output=10))
    agent = Agent(provider=provider, tools=[city_id], cost_budget_usd=1)

    with pytest.raises(LimitError, match=r"cost \$2.0010, past its budget of \$1$"):
        await agent.run("Find Paris.")


async def test_a_cost_budget_or_a_ledger_needs_a_price_for_the_model():
    agent = Agent(provider=Scripted(), cost_budget_usd=1)
    unpriced = Scripted(replies=[answering("Hi.")])
    keeping = Agent(provider=unpriced, ledger=MemoryLedger(), scopes=["all"])

    with pytest.raises(ValueError, match="A cost budget needs a price for test"):
        agent.stream("Hi.")
    with pytest.raises(ValueError, match="A ledger needs a price for test"):
        await keeping.run("Hi.")


async def test_a_ledger_with_no_scope_to_charge_is_refused_before_the_model_is_asked():
    provider = Scripted(replies=[answering("Hi.")], price=Price(input=1, output=1))
    agent = Agent(name="weather", provider=provider, ledger=MemoryLedger())

    with pytest.raises(ValueError, match="A ledger needs scopes to charge, and weather has none"):
        await agent.run("Hi.")

    assert provider.prompts == []


async def test_agents_made_for_each_request_spend_from_one_ledger():
    replies = [answering(text, Usage(input_tokens=1_000)) for text in ("One.", "Two.")]
    provider = Scripted(replies=replies, price=Price(input=1, output=10))
    ledger = MemoryLedger()

    for user in ("ada", "bob"):
        await Agent(provider=provider, ledger=ledger, scopes=[user, "ops"]).run("Hi.")

    assert ledger.spent_usd == pytest.approx({"ada": 0.001, "bob": 0.001, "ops": 0.002})


async def test_a_ledger_is_charged_for_each_reply_and_refuses_once_a_scope_is_spent():
    replies = [answering(text, Usage(input_tokens=1_000)) for text in ("One.", "Two.")]
    provider = Scripted(replies=replies, price=Price(input=1, output=10))
    ledger = MemoryLedger(limits_usd={"ada": 0.0015})
    agent = Agent(provider=provider, ledger=ledger, scopes=["ada", "ops"])

    await agent.run("Hi.")
    await agent.run("Hi again.")
    with pytest.raises(LimitError, match=r"ada has spent \$0.0020, its limit of \$0.0015"):
        await agent.run("Once more.")

    assert len(provider.prompts) == 2
    assert ledger.spent_usd == pytest.approx({"ada": 0.002, "ops": 0.002})


async def test_a_long_result_is_cut_and_kept_whole_for_the_model_to_read_on():
    def write(prompt: Prompt) -> Message:
        (last,) = prompt.messages[-1].parts
        if not isinstance(last, ToolResult):
            return calling(ToolCall(id="1", name="logbook", arguments="{}"))
        seen = Message(role=Role.USER, parts=list(last.content)).text
        if found := re.search(r"handle (\S+), offset (\d+)", seen):
            arguments = json.dumps({"handle": found[1], "offset": int(found[2])})
            return calling(ToolCall(id="2", name="read_result", arguments=arguments))
        return answering(seen)

    provider = Scripted(reply=write)
    agent = Agent(provider=provider, tools=[logbook], store=MemoryStore(), result_chars=12)

    run = await agent.run("What does the logbook say?")

    assert [spec.name for spec in provider.prompts[0].tools] == ["logbook", "read_result"]
    (cut,) = run.added[2].parts
    assert isinstance(cut, ToolResult)
    kept = Message(role=Role.USER, parts=list(cut.content)).text
    assert kept.startswith("012345678901\n\n[Cut to the first 12 of 30 characters. Read on with")
    assert run.text == "234567890123\n\n[Characters 12 to 24 of 30. Read on from offset 24.]"


async def test_a_tools_own_limit_wins_and_without_a_store_the_note_only_says_what_was_cut():
    looking = calling(ToolCall(id="1", name="headline", arguments="{}"))
    provider = Scripted(replies=[looking, answering("Done.")])
    agent = Agent(provider=provider, tools=[headline], result_chars=12)

    run = await agent.run("What is the headline?")

    assert [spec.name for spec in provider.prompts[0].tools] == ["headline"]
    (result,) = run.added[2].parts
    assert isinstance(result, ToolResult)
    assert result.content == [Text(text="01234\n\n[Cut to the first 5 of 30 characters.]")]


def wrote(text: str) -> Text:
    """Return what a summary puts a message of the user's back as."""
    return Text(text=Run.wrote + text)


async def test_a_long_conversation_is_summed_up_and_goes_on_from_the_summary(weather):
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    long = Message(
        role=Role.ASSISTANT,
        parts=[Thinking(text="Look it up."), looking],
        stop=StopReason.TOOL_CALLS,
        usage=Usage(input_tokens=140, output_tokens=20),
    )
    recap = Message(
        role=Role.ASSISTANT,
        parts=[Thinking(text="Sum up."), Text(text="Paris is city_042. Next: its forecast.")],
        stop=StopReason.END_TURN,
        usage=Usage(input_tokens=170, output_tokens=12),
    )
    settings = Settings(effort=Effort.LOW, max_tokens=10, stop_sequences=["END"])
    agent, provider = weather(
        long, recap, answering("Sunny."), compact_at_tokens=150, settings=settings,
    )

    stream = agent.stream("Find Paris, then its forecast.")
    pieces = [piece async for piece in stream]

    asked, summing, going_on = provider.prompts
    assert summing.messages[:-1] == [*asked.messages, *stream.added[1:3]]
    assert summing.messages[-1].text == Agent.summarizing
    assert summing.tools == asked.tools and not summing.use_tools
    assert (summing.effort, summing.max_tokens, summing.stop_sequences) == (Effort.LOW, None, [])
    summary = stream.added[3]
    noted = Compaction(text=Agent.summarized + "Paris is city_042. Next: its forecast.")
    assert summary.summary and summary.role is Role.USER
    assert summary.parts == [noted, wrote("Find Paris, then its forecast.")]
    assert going_on.messages == [summary]
    assert noted in pieces
    assert stream.text == "Sunny."
    assert stream.usage == Usage(input_tokens=310, output_tokens=32)


async def test_a_new_prompt_sums_up_what_came_before_it_from_just_over_half_the_limit(weather):
    recap = answering("Oslo has 3C.", Usage(input_tokens=90, output_tokens=5))
    agent, provider = weather(recap, answering("18C."), answering("18C."), compact_at_tokens=150)
    earlier = [Agent.asking("Oslo? Be brief."), answering("3C.", Usage(input_tokens=79))]
    longer = [earlier[0], answering("3C.", Usage(input_tokens=80))]

    summed = await agent.run("And Paris?", history=longer)
    whole = await agent.run("And Paris?", history=earlier)

    summary, prompt, _ = summed.added
    assert provider.prompts[0].messages[:-1] == longer
    assert summary.parts == [
        Compaction(text=Agent.summarized + "Oslo has 3C."), wrote("Oslo? Be brief."),
    ]
    assert provider.prompts[1].messages == [summary, prompt] and prompt.text == "And Paris?"
    assert not any(message.summary for message in whole.added)


async def test_a_finished_step_sums_up_once_the_model_can_say_so(weather):
    done = ToolCall(id="1", name="step_done", arguments='{"finished": "Looked Paris up"}')
    said = calling(done).model_copy(update={"usage": Usage(input_tokens=100)})
    looked = calling(ToolCall(id="2", name="city_id", arguments='{"name": "Paris"}'))
    midway = looked.model_copy(update={"usage": Usage(input_tokens=100)})
    agent, provider = weather(
        midway, said, answering("Found it."), answering("Bye."),
        compact_at_tokens=150, step_tool=True,
    )
    without, _ = weather(answering("Hi."))

    run = await agent.run("Find Paris.")
    await without.run("Hi.")

    assert [message.summary for message in run.added] == [False] * 5 + [True, False]
    assert run.added[4].parts == [
        ToolResult(call_id="1", content=[Text(text="Noted: Looked Paris up")]),
    ]
    assert "step_done" in {spec.name for spec in provider.prompts[0].tools}
    assert "step_done" not in {spec.name for spec in without.provider.prompts[0].tools}


async def test_the_users_own_words_outlive_every_summary(weather):
    full = Usage(input_tokens=2_000)
    agent, provider = weather(
        answering("First recap."), answering("One.", full),
        answering("Second recap."), answering("Two.", full),
        compact_at_tokens=1_000,
    )
    first = [Agent.asking("Never touch setup.py."), answering("Noted.", full)]

    one = await agent.run("Fix the parser.", history=first)
    two = await agent.run("Now the docs.", history=one.messages)

    assert two.added[0].parts == [
        Compaction(text=Agent.summarized + "Second recap."),
        wrote("Never touch setup.py."),
        wrote("Fix the parser."),
    ]
    assert provider.prompts[-1].messages == two.added[:2]


async def test_a_long_paste_is_cut_so_the_users_other_words_stay_whole(weather):
    agent, _ = weather(answering("A recap."), answering("Done."), compact_at_tokens=1_000)
    history = [
        Agent.asking("Never touch setup.py."),
        Agent.asking("Read this log. " + "word " * 2_000),
        answering("Read.", Usage(input_tokens=2_000)),
    ]

    run = await agent.run("Now the docs.", history=history)

    _, rule, paste = run.added[0].parts
    assert rule == wrote("Never touch setup.py.")
    assert isinstance(paste, Text) and paste.text.startswith(Run.wrote + "Read this log. word")
    assert paste.text.endswith(Run.cut_short) and len(paste.text) < 600


async def test_a_summary_for_a_new_prompt_counts_toward_its_budget(weather):
    recap = answering("A recap.", Usage(input_tokens=90, output_tokens=5))
    reply = answering("Hi.", Usage(input_tokens=10))
    agent, _ = weather(recap, reply, compact_at_tokens=100, token_budget=100)

    with pytest.raises(LimitError, match="105 tokens"):
        await agent.run("Hi.", history=[Agent.asking("Before."), answering("Yes.", recap.usage)])


async def test_a_run_goes_on_whole_when_no_summary_comes_back(weather):
    nothing = Message(role=Role.ASSISTANT, stop=StopReason.REFUSAL)
    agent, provider = weather(nothing, answering("Hi."), compact_at_tokens=100)
    history = [Agent.asking("Before."), answering("Yes.", Usage(input_tokens=200))]

    run = await agent.run("Hi.", history=history)

    assert provider.prompts[1].messages == [*history, run.added[0]]
    assert run.text == "Hi."


@pytest.mark.parametrize(
    ("fields", "limit"),
    [
        ({}, 150_000),
        ({"price": Price(input=1, output=5, long_from_tokens=100_000)}, 80_000),
        ({"context_window": 32_000}, 25_600),
        ({"context_window": 1_000_000}, 150_000),
    ],
)
def test_a_conversation_is_summed_up_by_default_before_its_model_costs_more_or_is_full(
    fields, limit,
):
    provider = Scripted(**fields)

    assert Agent(provider=provider).compact_at_tokens == limit
    assert Agent(provider=provider, compact_at_tokens=500_000).compact_at_tokens == 500_000
    assert Agent(provider=provider, compact_at_tokens=None).compact_at_tokens is None


async def test_context_tokens_count_from_the_latest_reply_or_summary(weather):
    agent, _ = weather(answering("Hi.", Usage(input_tokens=900, output_tokens=100)))
    summary = Message(
        role=Role.USER,
        parts=[Text(text="Notes.")],
        usage=Usage(input_tokens=5000, output_tokens=300),
        summary=True,
    )

    run = await agent.run("Hello.")
    compacted = agent.stream("Go on.", history=[Agent.asking("Before."), summary])

    assert run.context_tokens == 1000
    assert compacted.context_tokens == 300


async def test_each_request_comes_after_a_reading_of_how_full_the_context_is(kernel):
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    long = calling(looking).model_copy(update={"usage": Usage(input_tokens=140, output_tokens=20)})
    recap = answering("Paris is city_042.", Usage(input_tokens=170, output_tokens=12))
    provider = Scripted(replies=[long, recap, answering("Sunny.")], context_window=200_000)
    agent = Agent(provider=provider, tools=[city_id, forecast], compact_at_tokens=150)
    readings: list[ContextRead] = []

    async def heard(reading: ContextRead) -> None:
        readings.append(reading)

    kernel.root.on(ContextRead, heard)
    run = await agent.run("Find Paris, then its forecast.", kernel=kernel)

    assert [(reading.tokens, reading.window) for reading in readings] == [
        (0, 200_000), (160, 200_000), (12, 200_000),
    ]
    assert all(reading.run is run for reading in readings)


async def test_a_prompt_starts_from_the_latest_summary_in_the_history(weather):
    agent, provider = weather(answering("Ok."))
    summary = Message(role=Role.USER, parts=[Text(text="Notes.")], summary=True)
    earlier = [Agent.asking("Long ago."), answering("Back then."), summary, answering("Noted.")]

    run = await agent.run("Next?", history=earlier)

    assert provider.prompts[0].messages == [summary, answering("Noted."), Agent.asking("Next?")]
    assert run.messages[:4] == earlier


@pytest.fixture
def haiku(tmp_path) -> Skill:
    """A skill whose SKILL.md says how to answer as a haiku."""
    folder = tmp_path / "haiku"
    folder.mkdir()
    (folder / "SKILL.md").write_text(
        "---\nname: haiku\ndescription: Answer as a haiku.\n---\nThree lines: 5, 7, 5.\n",
    )
    return Skill.load(folder)


async def test_a_preview_is_the_first_request_without_the_model_or_the_store(kernel):
    kernel.root.on(ListInstructions, ListInstructions.offering("Work in the repo."))
    provider = Scripted()
    store = MemoryStore()
    agent = Agent(provider=provider, instructions="Be kind.", tools=[city_id], store=store)

    prompt = await agent.preview("Hi.", session="ada", kernel=kernel)

    assert [message.text for message in prompt.messages] == ["Work in the repo.\n\nBe kind.", "Hi."]
    assert [spec.name for spec in prompt.tools] == ["city_id"]
    assert provider.prompts == [] and store.sessions == {}


async def test_an_agent_lists_its_skills_and_reads_one_when_it_needs_to(weather, haiku):
    reading = calling(ToolCall(id="1", name="skill", arguments='{"name": "haiku"}'))
    agent, provider = weather(
        reading, answering("Sun on Paris"), instructions="Be kind.", skills=[haiku],
    )

    run = await agent.run("Weather as a poem?")

    briefing = provider.prompts[0].messages[0]
    written = (haiku.directory / "SKILL.md").read_text()
    assert briefing.role is Role.SYSTEM and briefing.text.startswith("Be kind.\n\nYou have")
    assert "- haiku: Answer as a haiku." in briefing.text
    assert [spec.name for spec in provider.prompts[0].tools] == ["city_id", "forecast", "skill"]
    assert run.added[2].parts == [ToolResult(call_id="1", content=[Text(text=written)])]


async def test_plugins_add_instructions_and_skills_ahead_of_the_agents_own(
    kernel, weather, haiku,
):
    kernel.root.on(ListInstructions, ListInstructions.offering("Work in the repo."))
    kernel.root.on(ListSkills, ListSkills.offering(haiku))
    reading = calling(ToolCall(id="1", name="skill", arguments='{"name": "haiku"}'))
    agent, provider = weather(reading, answering("Sun on Paris"), instructions="Be kind.")

    run = await agent.run("Weather as a poem?", kernel=kernel)

    briefing = provider.prompts[0].messages[0]
    written = (haiku.directory / "SKILL.md").read_text()
    assert briefing.text.startswith("Work in the repo.\n\nBe kind.\n\nYou have")
    assert "- haiku: Answer as a haiku." in briefing.text
    assert run.added[2].parts == [ToolResult(call_id="1", content=[Text(text=written)])]


async def test_instructions_go_first_as_a_system_message(weather):
    agent, provider = weather(answering("Ok."), instructions="Be brief.")

    await agent.run("Hi.")

    brief = Message(role=Role.SYSTEM, parts=[Text(text="Be brief.")])
    assert provider.prompts[0].messages == [brief, Agent.asking("Hi.")]


async def test_in_a_kernel_an_agent_also_reaches_the_tools_its_plugins_offer(kernel):
    provider = Scripted(
        replies=[
            calling(ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')),
            answering("Found it."),
        ],
    )
    await kernel.load(CityTools())
    agent = Agent(provider=provider, tools=[forecast])

    run = await agent.run("Find Paris.", kernel=kernel)

    assert [spec.name for spec in provider.prompts[0].tools] == ["city_id", "forecast"]
    assert run.added[2].parts == [ToolResult(call_id="1", content=[Text(text="city_042")])]


async def test_an_agents_own_tools_reach_only_its_own_runs(kernel, weather):
    equipped, _ = weather(answering("Ok."))
    bare_provider = Scripted(replies=[answering("Ok.")])
    bare = Agent(provider=bare_provider)

    await asyncio.gather(equipped.run("Hi.", kernel=kernel), bare.run("Hi.", kernel=kernel))

    assert bare_provider.prompts[0].tools == []


async def test_a_call_that_ended_is_heard_of_with_the_result_the_model_reads(kernel, weather):
    async def shout(event: RunTool, proceed) -> ToolResult:
        result = await proceed(event)
        return result.model_copy(update={"content": [Text(text=result.content[0].text.upper())]})

    async def note(event: ToolCallEnded) -> None:
        ended.append((event.call, event.result, event.run))

    ended: list[tuple[ToolCall, ToolResult, Run[Any]]] = []
    kernel.root.on(ToolCallEnded, note)
    agent, _ = weather(
        calling(
            ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}'),
            ToolCall(id="2", name="nobody_offers_this"),
        ),
        answering("Done."),
    )
    kernel.root.on(RunTool, shout)

    run = await agent.run("Find Paris.", kernel=kernel)

    calls, results = run.added[1].parts, run.added[2].parts
    assert sorted(ended, key=lambda heard: heard[0].id) == [
        (call, result, run) for call, result in zip(calls, results, strict=True)
    ]
    assert results[0].content == [Text(text="CITY_042")] and results[1].is_error


async def test_a_wrapper_on_run_tool_can_refuse_a_call(kernel, weather):
    looking = calling(ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}'))
    agent, _ = weather(looking, answering("Ok."))
    kernel.root.on(RunTool, refuse)

    run = await agent.run("Find Paris.", kernel=kernel)

    denied = ToolResult(call_id="1", content=[Text(text="denied")], is_error=True)
    assert run.added[2].parts == [denied]


@pytest.mark.parametrize("name", ["anthropic", "openai"])
async def test_an_agent_with_two_tools_finishes_a_two_step_task(recorded, name):
    if name == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY", "replayed")
        provider: BaseProvider = Anthropic(model="claude-opus-5-5", api_key=key)
    else:
        key = os.environ.get("OPENAI_API_KEY", "replayed")
        provider = OpenAI(model="gpt-5.4-nano", api_key=key)
    provider.open(recorded(f"{name}_two_tools", provider.base_url))
    forecaster = Agent(
        provider=provider,
        instructions="Answer with the tools. Look up a city's id before its forecast.",
        tools=[city_id, forecast],
    )

    run = await forecaster.run("What is the forecast in Paris?")

    parts = [part for message in run.added for part in message.parts]
    called = [part.name for part in parts if isinstance(part, ToolCall)]
    assert called == ["city_id", "forecast"]
    assert run.added[-1].stop is StopReason.END_TURN
    assert "18" in run.text


@pytest.mark.parametrize("name", ["anthropic", "openai"])
async def test_an_agent_with_tools_gives_a_typed_answer(recorded, name):
    if name == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY", "replayed")
        provider: BaseProvider = Anthropic(model="claude-opus-5-5", api_key=key)
    else:
        key = os.environ.get("OPENAI_API_KEY", "replayed")
        provider = OpenAI(model="gpt-5.4-nano", api_key=key)
    provider.open(recorded(f"{name}_typed_output", provider.base_url))
    reporter = Agent(
        provider=provider,
        instructions="Answer with the tools. Look up a city's id before its forecast.",
        tools=[city_id, forecast],
        output=Report,
    )

    run = await reporter.run("Report on the weather in Paris.")

    assert run.output == Report(city="Paris", celsius=18, sky="sunny")


@pytest.mark.parametrize("name", ["anthropic", "openai"])
async def test_a_conversation_summed_up_live_still_finishes_the_task(recorded, name):
    if name == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY", "replayed")
        provider: BaseProvider = Anthropic(model="claude-haiku-5-5", api_key=key)
    else:
        key = os.environ.get("OPENAI_API_KEY", "replayed")
        provider = OpenAI(model="gpt-5.4-nano", api_key=key)
    provider.open(recorded(f"{name}_compacted", provider.base_url))
    forecaster = Agent(
        provider=provider,
        instructions="Answer with the tools. Look up a city's id before its forecast.",
        tools=[city_id, forecast],
        compact_at_tokens=9_000,
    )
    oslo = answering("Oslo has 3C and rain.", Usage(input_tokens=9_000, output_tokens=1_000))
    earlier = [Agent.asking("What is the forecast in Oslo? Always answer in capitals."), oslo]

    run = await forecaster.run("What is the forecast in Paris?", history=earlier)

    assert [message.summary for message in run.added].index(True) == 0
    assert sum(message.summary for message in run.added) == 1
    assert "18" in run.text and run.text == run.text.upper()


async def test_a_provider_that_sums_up_itself_is_asked_to_and_its_summary_goes_back():
    summing = Compaction(text="Oslo has 3C and rain.", provider_data={"scripted": {"seal": "x"}})
    summed = Message(role=Role.ASSISTANT, parts=[summing], usage=Usage(output_tokens=9))
    provider = Compacting(replies=[summed, answering("18C."), answering("3C.")])
    agent = Agent(provider=provider, tools=[city_id], compact_at_tokens=2_000)
    full = answering("3C and rain.", Usage(input_tokens=3_000))
    history = [Agent.asking("Oslo?"), full]

    stream = agent.stream("And Paris?", history=history)
    pieces = [piece async for piece in stream]
    later = await agent.run("Oslo again?", history=stream.messages)

    asked, going_on, _ = provider.prompts
    assert asked.summarize and asked.messages == history and asked.tools == going_on.tools
    assert asked.use_tools and not going_on.summarize
    assert summing in pieces
    assert stream.added[0].parts == [summing, wrote("Oslo?")]
    assert provider.prompts[2].messages[0] == stream.added[0]
    assert later.text == "3C."
