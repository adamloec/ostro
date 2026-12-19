"""Both transcript stores, held to one contract, and what only the file store does."""

import pytest

from ostro.messages import File, Message, Role, Text, Thinking, ToolCall
from ostro.stores import BaseStore, FileStore, MemoryStore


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

    await store.append("ada", [first])
    await store.append("ada", [second])

    assert await store.load("ada") == [first, second]


async def test_a_session_not_seen_before_is_empty_and_sessions_stay_apart(store):
    await store.append("ada", conversation())

    assert await store.load("grace") == []
    assert len(await store.load("ada")) == 2


async def test_changing_what_was_loaded_leaves_the_store_alone(store):
    await store.append("ada", conversation())

    loaded = await store.load("ada")
    loaded[0].parts.clear()

    assert (await store.load("ada"))[0].parts


async def test_a_file_store_keeps_one_line_a_message_that_another_store_reads(tmp_path):
    folder = tmp_path / "chats"
    await FileStore(directory=folder).append("ada", conversation())

    lines = (folder / "ada.jsonl").read_text().splitlines()

    assert len(lines) == 2
    assert await FileStore(directory=folder).load("ada") == conversation()


@pytest.mark.parametrize("session", ["../escape", "a/b", "", ".hidden"])
async def test_a_file_store_refuses_a_session_id_that_is_not_a_plain_name(tmp_path, session):
    files = FileStore(directory=tmp_path)

    with pytest.raises(ValueError, match="plain name"):
        await files.append(session, conversation())
