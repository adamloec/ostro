from ostro.lib.sse import server_events


async def lines(*items: str):
    for item in items:
        yield item


async def test_events_come_back_named_with_their_data():
    stream = lines("event: ping", "data: {}", "", "data: one", "data: two", "", ": a comment", "")

    events = [event async for event in server_events(stream)]

    assert events == [("ping", "{}"), ("message", "one\ntwo")]


async def test_a_last_event_without_a_blank_line_still_arrives():
    events = [event async for event in server_events(lines("data: [DONE]"))]

    assert events == [("message", "[DONE]")]
