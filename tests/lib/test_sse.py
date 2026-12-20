"""Server-sent events: events split out of text however it arrives."""

from ostro.lib.sse import server_events


async def pieces(*items: str):
    for item in items:
        yield item


async def test_events_come_back_named_with_their_data():
    stream = pieces("event: ping\ndata: {}\n\ndata: one\ndata: two\n\n: a comment\n\n")

    events = [event async for event in server_events(stream)]

    assert events == [("ping", "{}"), ("message", "one\ntwo")]


async def test_a_last_event_without_a_blank_line_still_arrives():
    events = [event async for event in server_events(pieces("data: [DONE]"))]

    assert events == [("message", "[DONE]")]


async def test_an_event_split_across_pieces_arrives_whole():
    stream = pieces("event: pi", "ng\nda", "ta: {\"a\"", ": 1}\n", "\ndata: two\n\n")

    events = [event async for event in server_events(stream)]

    assert events == [("ping", '{"a": 1}'), ("message", "two")]


async def test_any_line_ending_works_even_split_between_its_characters():
    stream = pieces("data: one\r", "\n\r", "\ndata: two\r\rdata: three\n\n")

    events = [event async for event in server_events(stream)]

    assert events == [("message", "one"), ("message", "two"), ("message", "three")]
