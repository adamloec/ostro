import pytest
from pydantic import TypeAdapter, ValidationError

from ostro.messages import (
    Chunk,
    Compaction,
    File,
    Message,
    Role,
    StopReason,
    Text,
    Thinking,
    ToolCall,
    ToolResult,
    Usage,
)


@pytest.fixture
def reply() -> Message:
    """A complete assistant reply: thinking with a signature, text and a tool call."""
    return Message(
        role=Role.ASSISTANT,
        parts=[
            Thinking(
                text="The user wants the weather.",
                provider_data={"anthropic": {"signature": "sig"}},
            ),
            Text(text="Let me check."),
            ToolCall(id="call_1", name="weather", arguments='{"city": "Paris"}'),
        ],
        usage=Usage(input_tokens=120, output_tokens=40, cache_read_tokens=100),
        stop=StopReason.TOOL_CALLS,
        model="claude-test",
    )


@pytest.fixture
def stream() -> list[Chunk]:
    """The chunks a provider would stream for ``reply``."""
    return [
        Chunk(model="claude-test", usage=Usage(input_tokens=120, cache_read_tokens=100)),
        Chunk(index=0, part=Thinking()),
        Chunk(index=0, text="The user wants "),
        Chunk(index=0, text="the weather."),
        Chunk(index=0, provider_data={"anthropic": {"signature": "sig"}}),
        Chunk(index=1, part=Text(text="Let ")),
        Chunk(index=1, text="me check."),
        Chunk(index=2, part=ToolCall(id="call_1", name="weather")),
        Chunk(index=2, text='{"city": '),
        Chunk(index=2, text='"Paris"}'),
        Chunk(
            usage=Usage(input_tokens=120, output_tokens=40, cache_read_tokens=100),
            stop=StopReason.TOOL_CALLS,
        ),
    ]


def test_a_transcript_round_trips_through_json(reply):
    transcripts = TypeAdapter(list[Message])
    transcript = [
        Message(role=Role.SYSTEM, parts=[Text(text="Be brief.")]),
        Message(
            role=Role.USER,
            parts=[
                Text(text="What is in this picture?"),
                File(media_type="image/png", data=b"\x89PNG\x00"),
            ],
            cache_point=True,
        ),
        reply,
        Message(
            role=Role.USER,
            parts=[ToolResult(call_id="call_1", content=[Text(text="18C and sunny")])],
        ),
        Message(
            role=Role.USER,
            parts=[File(media_type="application/pdf", url="https://example.com/a.pdf")],
        ),
    ]

    assert transcripts.validate_json(transcripts.dump_json(transcript)) == transcript


def test_a_streamed_reply_folds_into_the_same_message_as_the_complete_one(reply, stream):
    message = Message(role=Role.ASSISTANT)

    for chunk in stream:
        message.absorb(chunk)

    assert message == reply


def test_folding_a_stream_leaves_its_chunks_unchanged(stream):
    message = Message(role=Role.ASSISTANT)

    for chunk in stream:
        message.absorb(chunk)

    assert stream[1].part == Thinking()


def test_streamed_text_cannot_join_a_file():
    message = Message(role=Role.USER, parts=[File(media_type="image/png", data=b"x")])

    with pytest.raises(ValueError, match="file part takes no streamed text"):
        message.absorb(Chunk(index=0, text="oops"))


def test_a_file_needs_exactly_one_of_data_or_url():
    with pytest.raises(ValidationError, match="exactly one of data or url"):
        File(media_type="image/png")
    with pytest.raises(ValidationError, match="exactly one of data or url"):
        File(media_type="image/png", data=b"x", url="https://example.com/x.png")


def test_a_messages_chunks_fold_back_into_the_same_message():
    message = Message(
        role=Role.ASSISTANT,
        parts=[Thinking(text="Hmm."), Text(text="Hi."), ToolCall(id="1", name="look")],
        usage=Usage(input_tokens=3, output_tokens=4),
        stop=StopReason.TOOL_CALLS,
        model="m",
    )
    folded = Message(role=Role.ASSISTANT)

    for chunk in message.chunks():
        folded.absorb(chunk)

    assert folded == message


def test_usage_adds_field_by_field():
    total = Usage(input_tokens=10, output_tokens=2) + Usage(input_tokens=5, cache_write_tokens=7)

    assert total == Usage(input_tokens=15, output_tokens=2, cache_write_tokens=7)


def test_usage_adds_costs_when_either_is_known():
    assert (Usage(cost_usd=0.5) + Usage(cost_usd=0.25)).cost_usd == 0.75
    assert (Usage() + Usage(cost_usd=0.5)).cost_usd == 0.5
    assert (Usage() + Usage()).cost_usd is None


def test_usage_totals_every_token_counted():
    usage = Usage(input_tokens=10, output_tokens=5, cache_read_tokens=100, cache_write_tokens=20)

    assert usage.total == 135


def test_a_messages_text_joins_its_text_parts_only():
    message = Message(
        role=Role.ASSISTANT,
        parts=[Thinking(text="hmm"), Text(text="It is "), Text(text="sunny.")],
    )

    assert message.text == "It is sunny."


def test_a_reply_that_holds_a_compaction_is_a_summary():
    reply = Message(role=Role.ASSISTANT)

    reply.absorb(Chunk(index=0, part=Compaction()))
    started = reply.summary
    reply.absorb(Chunk(index=0, text="The user asked for the reset code."))

    assert not started and reply.summary


def test_a_compaction_that_wrote_nothing_is_no_summary():
    reply = Message(role=Role.ASSISTANT)

    for chunk in [Chunk(index=0, part=Compaction()), Chunk(index=1, part=Text(text="Hi."))]:
        reply.absorb(chunk)

    assert not reply.summary
