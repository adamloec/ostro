"""Both transcript stores, held to one contract, and what only the file store does."""

import pytest

from ostro import File, Message, Role, Text, Thinking, ToolCall
from ostro.lib.exceptions import ConflictError
from ostro.storage import BaseStore, FileStore, MemoryStore


@pytest.fixture(params=["memory", "file"])
def store(request, tmp_path) -> BaseStore:
    return MemoryStore() if request.param == "memory" else FileStore(directory=tmp_path / "chats")


def conversation() -> list[Message]:
    reasoning = Thinking(text="Look it up.", provider_data={"anthropic": {"signature": "sig"}})
    calling = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    picture = File(media_type="image/png", data=b"\x89")
    return [
        Message(role=Role.USER, parts=[Text(text="Hi."), picture]),
        Message(role=Role.ASSISTANT, parts=[reasoning, calling]),
    ]


async def test_a_session_gives_back_what_was_appended_in_order(store):
    first, second = conversation()

    await store.append("ada", [first], at=0)
    await store.append("ada", [second], at=1)

    assert await store.load("ada") == [first, second]


async def test_a_session_not_seen_before_is_empty_and_sessions_stay_apart(store):
    await store.append("ada", conversation(), at=0)

    assert await store.load("grace") == []
    assert len(await store.load("ada")) == 2


async def test_a_write_made_twice_keeps_each_message_once(store):
    first, second = conversation()

    await store.append("ada", [first], at=0)
    await store.append("ada", [first, second], at=0)
    await store.append("ada", [second], at=1)

    assert await store.load("ada") == [first, second]


@pytest.mark.parametrize("place", [0, 3])
async def test_a_write_where_the_session_does_not_end_is_refused(store, place):
    first, second = conversation()
    await store.append("ada", [first, second], at=0)

    with pytest.raises(ConflictError, match=f"session ada: place {place}"):
        await store.append("ada", [second], at=place)

    assert await store.load("ada") == [first, second]


async def test_text_kept_under_a_handle_reads_back_whole(store):
    text = "one\u2028two\x85three\nfour"

    await store.keep_text("notes", text)

    assert await store.read_text("notes") == text
    with pytest.raises(ValueError, match="Nothing is kept as others"):
        await store.read_text("others")


async def test_changing_what_was_loaded_leaves_the_store_alone(store):
    await store.append("ada", conversation(), at=0)

    loaded = await store.load("ada")
    loaded[0].parts.clear()

    assert (await store.load("ada"))[0].parts


async def test_a_deleted_session_is_gone_and_the_others_stay(store):
    await store.append("ada", conversation(), at=0)
    await store.append("grace", conversation(), at=0)

    await store.delete("ada")
    await store.delete("nobody")

    assert await store.load("ada") == []
    assert len(await store.load("grace")) == 2


async def test_a_file_store_keeps_one_line_a_message_that_another_store_reads(tmp_path):
    folder = tmp_path / "chats"
    await FileStore(directory=folder).append("ada", conversation(), at=0)

    lines = (folder / "ada.jsonl").read_text().splitlines()

    assert len(lines) == 2
    assert await FileStore(directory=folder).load("ada") == conversation()


@pytest.mark.parametrize("session", ["../escape", "a/b", "", ".hidden"])
async def test_a_file_store_refuses_a_session_id_that_is_not_a_plain_name(tmp_path, session):
    files = FileStore(directory=tmp_path)

    with pytest.raises(ValueError, match="plain name"):
        await files.append(session, conversation(), at=0)
