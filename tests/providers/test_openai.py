"""OpenAI's Responses API: the request body, the stream, and items that go back whole."""

import os

import pytest

from ostro.messages import (
    Compaction,
    File,
    Message,
    Part,
    Role,
    StopReason,
    Text,
    Thinking,
    ToolCall,
    ToolResult,
)
from ostro.providers import Effort, OpenAI, Prompt, ToolSpec


@pytest.fixture
def openai(recorded):
    """Return a function giving a Responses provider that replays, or records, one cassette."""

    def make(cassette: str) -> OpenAI:
        key = os.environ.get("OPENAI_API_KEY", "replayed")
        provider = OpenAI(model="gpt-5.4-nano", api_key=key)
        provider.open(recorded(f"openai_{cassette}", provider.base_url))
        return provider

    return make


@pytest.fixture
def city_id() -> ToolSpec:
    return ToolSpec(
        name="city_id",
        description="Find a city's id by its name.",
        parameters={
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
            "additionalProperties": False,
        },
    )


def test_a_prompt_becomes_the_responses_body(city_id):
    provider = OpenAI(model="gpt-5.4-nano", api_key="unused")
    calling = ToolCall(id="call_1", name="city_id", arguments='{"name": "Paris"}')
    messages = [
        Message(role=Role.SYSTEM, parts=[Text(text="Be brief.")]),
        Message(role=Role.USER, parts=[Text(text="Find Paris.")]),
        Message(role=Role.ASSISTANT, parts=[Thinking(text="Hmm."), calling]),
        Message(role=Role.USER, parts=[ToolResult(call_id="call_1", content=[Text(text="42")])]),
        Message(role=Role.SYSTEM, parts=[Text(text="Answer now.")]),
    ]
    prompt = Prompt(
        messages=messages,
        tools=[city_id],
        use_tools=False,
        max_tokens=500,
        effort=Effort.LOW,
        show_thinking=True,
        temperature=0.5,
        stop_sequences=["END"],
    )

    body = provider.body(prompt)

    assert body["instructions"] == "Be brief."
    assert body["input"] == [
        {"role": "user", "content": [{"type": "input_text", "text": "Find Paris."}]},
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "city_id",
            "arguments": '{"name": "Paris"}',
        },
        {"type": "function_call_output", "call_id": "call_1", "output": "42"},
        {"role": "developer", "content": [{"type": "input_text", "text": "Answer now."}]},
    ]
    assert body["tools"][0]["strict"] is False and body["tool_choice"] == "none"
    assert body["reasoning"] == {"effort": "low", "summary": "auto"}
    assert (body["max_output_tokens"], body["store"]) == (500, False)
    assert "stop" not in body and "temperature" not in body


def test_a_file_goes_by_its_link_or_with_its_bytes():
    link = File(media_type="application/pdf", url="https://example.com/a.pdf")
    inline = File(media_type="application/pdf", data=b"%PDF", name="a.pdf")

    assert OpenAI.content(link) == {
        "type": "input_file", "file_url": "https://example.com/a.pdf",
    }
    assert OpenAI.content(inline) == {
        "type": "input_file",
        "filename": "a.pdf",
        "file_data": "data:application/pdf;base64,JVBERg==",
    }


def test_sampling_goes_only_without_an_effort():
    provider = OpenAI(model="gpt-4.1-mini", api_key="unused")
    hello = Message(role=Role.USER, parts=[Text(text="hi")])

    body = provider.body(Prompt(messages=[hello], temperature=0.5, top_p=0.9))

    assert (body["temperature"], body["top_p"]) == (0.5, 0.9)


def test_an_item_openai_streamed_goes_back_whole():
    provider = OpenAI(model="gpt-5.4-nano", api_key="unused")
    item = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "sealed"}
    thinking = Thinking(text="", provider_data={"openai": {"item": item}})
    reply = Message(role=Role.ASSISTANT, parts=[thinking, Text(text="Hi.")])

    said = [{"type": "output_text", "text": "Hi."}]
    assert provider.items(reply) == [
        item,
        {"type": "message", "role": "assistant", "content": said},
    ]


def test_a_schema_is_closed_and_strict_only_when_every_field_is_required():
    required = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    }
    optional = {"type": "object", "properties": {"city": {"type": "string"}}}

    closed, strict = OpenAI.structured(required)
    _, loose = OpenAI.structured(optional)

    assert closed["additionalProperties"] is False and strict
    assert not loose


async def test_a_reasoning_tool_call_streams_in_and_goes_back_whole(openai, fold, city_id):
    provider = openai("reasoning_tool")
    asking = Message(role=Role.USER, parts=[Text(text="Find the id of Paris with the tool.")])
    prompt = Prompt(messages=[asking], tools=[city_id], effort=Effort.LOW)

    reply = await fold(provider, prompt)
    calls = [part for part in reply.parts if isinstance(part, ToolCall)]
    results: list[Part] = [
        ToolResult(call_id=call.id, content=[Text(text="city_042")]) for call in calls
    ]
    answer = await fold(
        provider,
        Prompt(messages=[asking, reply, Message(role=Role.USER, parts=results)], tools=[city_id]),
    )

    assert reply.stop is StopReason.TOOL_CALLS and calls[0].arguments == '{"name":"Paris"}'
    assert all("item" in part.provider_data["openai"] for part in reply.parts)
    assert answer.stop is StopReason.END_TURN and "city_042" in answer.text
    assert answer.usage is not None and answer.usage.output_tokens > 0


def test_compaction_asks_for_a_threshold_and_its_item_goes_back_whole():
    provider = OpenAI(model="gpt-5.4-nano", api_key="unused")
    hello = Message(role=Role.USER, parts=[Text(text="hi")])
    item = {"type": "compaction", "id": "cmp_1", "encrypted_content": "sealed"}
    reply = Message(role=Role.ASSISTANT)
    positions: dict[str, int] = {}

    body = provider.body(Prompt(messages=[hello], compact_at_tokens=2_000))
    for kind in ("response.output_item.added", "response.output_item.done"):
        for chunk in provider.chunks({"type": kind, "item": item}, positions):
            reply.absorb(chunk)

    assert body["context_management"] == [{"type": "compaction", "compact_threshold": 2_000}]
    assert isinstance(reply.parts[0], Compaction) and reply.summary
    assert provider.items(reply) == [item]
