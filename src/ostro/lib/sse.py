"""Server-sent events: the stream format both Anthropic and OpenAI-compatible APIs reply in."""

from collections.abc import AsyncGenerator, AsyncIterable


async def server_events(lines: AsyncIterable[str]) -> AsyncGenerator[tuple[str, str]]:
    """Yield each event in a stream of server-sent event lines as its name and its data.

    An event without an ``event:`` field is named ``message``. Several ``data:`` lines of one
    event are joined with newlines, and comment lines are skipped.
    """
    name, data = "message", []
    async for line in lines:
        if not line:
            if data:
                yield name, "\n".join(data)
            name, data = "message", []
            continue
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "event":
            name = value
        elif field == "data":
            data.append(value)
    if data:
        yield name, "\n".join(data)
