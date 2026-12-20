"""Server-sent events: the stream format the model APIs and MCP's HTTP transport reply in."""

from collections.abc import AsyncGenerator, AsyncIterable


async def server_events(text: AsyncIterable[str]) -> AsyncGenerator[tuple[str, str]]:
    r"""Yield each event of a server-sent event stream as its name and its data.

    The stream is read as text in whatever pieces it arrives in, and split into events at the
    blank lines between them, so each event takes one step however many lines it has. Lines may
    end in ``\n``, ``\r\n`` or ``\r``, even when a piece ends between ``\r`` and ``\n``.
    """
    held = ""
    async for piece in text:
        held += piece
        if held.endswith("\r"):
            continue
        if "\r" in held:
            held = held.replace("\r\n", "\n").replace("\r", "\n")
        *blocks, held = held.split("\n\n")
        for block in blocks:
            found = event(block)
            if found is not None:
                yield found
    for block in held.replace("\r\n", "\n").replace("\r", "\n").split("\n\n"):
        found = event(block)
        if found is not None:
            yield found


def event(block: str) -> tuple[str, str] | None:
    """Return one event's name and data from its lines, or None when it carries no data.

    An event without an ``event:`` field is named ``message``. Several ``data:`` lines are
    joined with newlines, and comment lines, which start with a colon, are skipped.
    """
    name, data = "message", []
    for line in block.split("\n"):
        field, _, value = line.partition(":")
        if field == "data":
            data.append(value.removeprefix(" "))
        elif field == "event":
            name = value.removeprefix(" ")
    return (name, "\n".join(data)) if data else None
