"""Sessions: a conversation held open, which people watch and steer while its agent works."""

import asyncio

import pytest

from ostro import (
    Agent,
    Entry,
    KeepMessages,
    Message,
    Role,
    Run,
    Session,
    Text,
    Thinking,
    ToolCall,
    tool,
)
from ostro.lib.exceptions import ProviderError
from ostro.storage import MemoryStore
from ostro.testing import Scripted, answering, calling


@pytest.fixture
def held() -> asyncio.Event:
    """Keeps the tool ``wait`` going until it is set."""
    return asyncio.Event()


@pytest.fixture
async def opened(held):
    """Opens sessions with an agent that gives the replies, and closes them."""
    sessions = []

    @tool
    async def wait() -> str:
        """Wait to be let go."""
        await held.wait()
        return "Waited."

    async def opened(*replies, store=None, **settings) -> Session:
        provider = Scripted(replies=list(replies), **settings)
        session = Session("ada", Agent(provider=provider, tools=[wait], store=store))
        await session.open()
        sessions.append(session)
        return session

    yield opened
    for session in sessions:
        await session.close()


async def reached(true) -> None:
    async with asyncio.timeout(5):
        while not true():
            await asyncio.sleep(0)


def shown(session: Session) -> list[tuple[bool, str, str]]:
    return [
        (entry.user, entry.part.kind, getattr(entry.part, "text", ""))
        for entry in session.transcript
    ]


waiting = calling(ToolCall(id="1", name="wait"))


async def test_whoever_watches_has_all_of_it_whenever_they_start(opened, held):
    session = await opened(waiting, answering("Done."))
    early, late = session.watch(), session.watch()
    assert await anext(early) == []

    await session.send("Go.")
    await reached(lambda: len(session.transcript) == 2)
    seen = [*await anext(late)]
    held.set()
    await session.turn
    async with asyncio.timeout(5):
        while seen != session.transcript:
            for entry in await anext(late):
                whole = seen[-1].joined(entry)
                seen[-1:] = [whole] if whole else [seen[-1], entry]

    assert shown(session) == [
        (True, "text", "Go."), (False, "tool_call", ""), (False, "tool_result", ""),
        (False, "text", "Done."),
    ]


async def test_what_is_said_while_it_works_joins_the_run_and_after_it_starts_one(opened, held):
    session = await opened(waiting, answering("Both."), answering("More."))

    first = await session.send("Go.")
    await reached(lambda: len(session.transcript) == 2)
    second = await session.send("And this.")
    held.set()
    await session.turn
    assert second is first and first.text == "Both." and not session.working

    third = await session.send("More?")
    await session.turn
    assert third is not first and third.text == "More."
    assert [message.text for message in third.history][-1] == "Both."


async def test_stopping_shows_how_the_call_that_went_ended(opened):
    session = await opened(waiting)

    await session.send("Go.")
    await reached(lambda: len(session.transcript) == 2)
    session.stop()
    await session.turn

    assert session.run.stopped
    assert session.transcript[-1].part.is_error


async def test_a_run_that_failed_raises_from_its_turn_and_the_session_goes_on(opened):
    replies = [ProviderError("It is down", retryable=False), answering("Back.")]

    def reply(prompt):
        written = replies.pop(0)
        if isinstance(written, Exception):
            raise written
        return written

    session = await opened(store=MemoryStore(), reply=reply)

    await session.send("Go.")
    with pytest.raises(ProviderError, match="It is down"):
        await session.turn
    session.start(None)
    await session.turn

    assert shown(session) == [(True, "text", "Go."), (False, "text", "Back.")]


async def test_a_kept_session_opens_with_what_was_said(opened):
    store = MemoryStore()
    first = await opened(answering("Hello."), store=store)
    await first.send("Hi.")
    await first.turn

    again = await opened(answering("Still here."), store=store)
    assert again.transcript == first.transcript

    await again.send("There?")
    await again.turn
    assert [message.text for message in await store.load("ada")][-1] == "Still here."


async def test_what_was_cut_off_goes_on_in_a_session_opened_later(opened):
    store = MemoryStore()
    first = await opened(waiting, store=store)
    await first.send("Go.")
    await reached(lambda: len(first.transcript) == 2)
    first.run.send("And the docs.")
    await first.close(stop=False)

    again = await opened(answering("Done."), store=store)
    again.start(None)
    await again.turn

    assert shown(again) == [
        (True, "text", "Go."), (False, "tool_call", ""), (False, "tool_result", ""),
        (True, "text", "And the docs."), (False, "text", "Done."),
    ]


@pytest.mark.parametrize("said", [None, "And?"])
async def test_a_call_that_a_crash_cut_off_is_answered_and_shown(opened, said):
    store = MemoryStore()
    asked = Message(role=Role.USER, parts=[Text(text="Go.")], starts_run=True)
    await store.append("ada", [asked, waiting], at=0)
    session = await opened(answering("Done."), store=store)

    await (session.send(said) if said else asyncio.sleep(0, session.start(None)))
    await session.turn

    kept = await store.load("ada")
    assert kept[2].parts[0].call_id == "1" and kept[2].parts[0].content[0].text == Run.lost
    assert [message.text for message in kept[3:]] == [*filter(None, [said]), "Done."]
    assert "tool_result" in [entry.part.kind for entry in session.transcript]


async def test_closing_ends_its_watches(opened):
    session = await opened()
    watch = session.watch()
    await anext(watch)

    await session.close()

    assert [entries async for entries in watch] == []


async def test_only_the_pieces_of_one_text_a_model_writes_join():
    said, thought = Entry(part=Text(text="a")), Entry(part=Thinking(text="b"))

    assert said.joined(Entry(part=Text(text="b"))) == Entry(part=Text(text="ab"))
    assert said.joined(thought) is None
    assert said.joined(Entry(user=True, part=Text(text="b"))) is None
    assert Entry(user=True, part=Text(text="a")).joined(said) is None


async def test_a_plugin_finds_the_session_its_run_is_in(opened):
    session = await opened(answering("Hi."), store=MemoryStore())
    found = []

    async def look(event, proceed):
        found.append(event.run.context.get(Session))
        await proceed(event)

    session.kernel.root.on(KeepMessages, look)
    await session.send("Hello.")
    await session.turn

    assert found and set(found) == {session}
