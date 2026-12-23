import json
import os

import httpx2
import pytest
from pydantic import ValidationError

from ostro import (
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
from ostro.lib.exceptions import ProviderError
from ostro.providers import Anthropic, Effort, Prompt, ToolSpec


@pytest.fixture
def anthropic(recorded):
    """Return a function giving an Anthropic provider that replays, or records, one cassette."""

    def make(cassette: str) -> Anthropic:
        key = os.environ.get("ANTHROPIC_API_KEY", "replayed")
        provider = Anthropic(model="claude-opus-5-5", api_key=key)
        provider.open(recorded(f"anthropic_{cassette}", provider.base_url))
        return provider

    return make


@pytest.fixture
def weather() -> ToolSpec:
    return ToolSpec(
        name="weather",
        description="Get the current weather in a city.",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string", "description": "The city's name."}},
            "required": ["city"],
        },
    )


async def test_a_text_reply_streams_into_a_text_part(anthropic, fold):
    prompt = Prompt(
        messages=[
            Message(role=Role.SYSTEM, parts=[Text(text="Answer with one word.")]),
            Message(role=Role.USER, parts=[Text(text="What is the capital of France?")]),
        ],
        effort=Effort.LOW,
    )

    reply = await fold(anthropic("text"), prompt)

    assert "Paris" in "".join(part.text for part in reply.parts if isinstance(part, Text))
    assert reply.stop is StopReason.END_TURN
    assert reply.model is not None and reply.model.startswith("claude-opus-5-5")
    assert reply.usage is not None and reply.usage.output_tokens > 0


async def test_a_tool_result_goes_back_and_the_model_answers_with_it(anthropic, fold, weather):
    messages = [
        Message(role=Role.SYSTEM, parts=[Text(text="Use tools when they help.")], cache_point=True),
        Message(role=Role.USER, parts=[Text(text="What is the weather in Paris right now?")]),
    ]
    first = await fold(
        anthropic("tool_call"), Prompt(messages=messages, tools=[weather]),
    )
    call = next(part for part in first.parts if isinstance(part, ToolCall))

    assert first.stop is StopReason.TOOL_CALLS
    assert call.name == "weather"
    assert json.loads(call.arguments)["city"] == "Paris"

    result = ToolResult(call_id=call.id, content=[Text(text="18C and sunny")])
    messages += [first, Message(role=Role.USER, parts=[result])]
    prompt = Prompt(messages=messages, tools=[weather])
    second = await fold(anthropic("tool_result"), prompt)

    assert second.stop is StopReason.END_TURN
    assert "18" in "".join(part.text for part in second.parts if isinstance(part, Text))


async def test_thinking_streams_with_the_signature_it_needs_back(anthropic, fold):
    prompt = Prompt(
        messages=[
            Message(role=Role.USER, parts=[Text(text="Is 1001 a prime number? Answer yes or no.")]),
        ],
        effort=Effort.HIGH,
        show_thinking=True,
    )

    reply = await fold(anthropic("thinking"), prompt)
    thinking = next(part for part in reply.parts if isinstance(part, Thinking))

    assert thinking.text
    assert thinking.provider_data["anthropic"]["signature"]


async def test_a_prompt_becomes_the_messages_api_body():
    provider = Anthropic(model="claude-opus-5-5", api_key="unused")
    prompt = Prompt(
        messages=[
            Message(role=Role.SYSTEM, parts=[Text(text="Be brief.")], cache_point=True),
            Message(
                role=Role.USER,
                parts=[
                    File(media_type="image/png", data=b"\x89PNG"),
                    File(media_type="application/pdf", url="https://example.com/a.pdf"),
                ],
            ),
            Message(
                role=Role.ASSISTANT,
                parts=[Thinking(text="from another provider"), Text(text="Seen.")],
            ),
            Message(role=Role.SYSTEM, parts=[Text(text="Now answer in French.")]),
        ],
        max_tokens=1_000,
        stop_sequences=["END"],
    )

    body = provider.body(prompt)

    assert body["system"] == [
        {"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}},
    ]
    assert body["messages"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw=="},
                },
                {"type": "document", "source": {"type": "url", "url": "https://example.com/a.pdf"}},
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "Seen."}]},
        {"role": "system", "content": [{"type": "text", "text": "Now answer in French."}]},
    ]
    assert body["max_tokens"] == 1_000
    assert body["stop_sequences"] == ["END"]
    assert "thinking" not in body


async def test_an_output_schema_is_closed_and_left_without_limits_it_cannot_enforce():
    schema = {
        "type": "object",
        "properties": {
            "minimum": {"type": "integer", "minimum": 0, "description": "A field named minimum."},
            "place": {"$ref": "#/$defs/Place"},
        },
        "$defs": {"Place": {"type": "object", "properties": {"name": {"maxLength": 9}}}},
    }
    provider = Anthropic(model="claude-opus-5-5", api_key="unused")
    hello = Message(role=Role.USER, parts=[Text(text="hi")])

    body = provider.body(Prompt(messages=[hello], output=schema, effort=Effort.LOW))

    assert body["output_config"] == {
        "effort": "low",
        "format": {
            "type": "json_schema",
            "schema": {
                "type": "object",
                "properties": {
                    "minimum": {"type": "integer", "description": "A field named minimum."},
                    "place": {"$ref": "#/$defs/Place"},
                },
                "$defs": {
                    "Place": {
                        "type": "object",
                        "properties": {"name": {}},
                        "additionalProperties": False,
                    },
                },
                "additionalProperties": False,
            },
        },
    }


async def test_an_error_status_raises_with_the_providers_message():
    transport = httpx2.MockTransport(
        lambda request: httpx2.Response(400, json={"error": {"message": "bad model"}}),
    )
    provider = Anthropic(model="nope", api_key="unused")
    provider.open(httpx2.AsyncClient(base_url=provider.base_url, transport=transport))
    prompt = Prompt(messages=[Message(role=Role.USER, parts=[Text(text="hi")])])

    with pytest.raises(ProviderError, match="bad model") as raised:
        async for _ in provider.stream(prompt):
            pass

    assert raised.value.context["status"] == 400


async def test_a_provider_refuses_to_be_made_without_a_key():
    with pytest.raises(ValidationError, match="api_key"):
        Anthropic.model_validate({"model": "claude-opus-5-5"})


async def test_the_key_never_shows_in_repr_or_a_dump():
    provider = Anthropic(model="claude-opus-5-5", api_key="sk-secret")

    assert "sk-secret" not in repr(provider)
    assert "api_key" not in provider.model_dump()


def test_caching_asks_for_it_and_sampling_is_left_out():
    provider = Anthropic(model="claude-opus-5-5", api_key="unused")
    hello = Message(role=Role.USER, parts=[Text(text="hi")])

    body = provider.body(Prompt(messages=[hello], cache=True, temperature=0.2, top_p=0.9))

    assert body["cache_control"] == {"type": "ephemeral"}
    assert "temperature" not in body and "top_p" not in body


def test_tools_off_keeps_them_and_asks_for_no_call():
    provider = Anthropic(model="claude-opus-5-5", api_key="unused")
    hello = Message(role=Role.USER, parts=[Text(text="hi")])
    look = ToolSpec(name="look", description="Look.")

    body = provider.body(Prompt(messages=[hello], tools=[look], use_tools=False))

    assert [tool["name"] for tool in body["tools"]] == ["look"]
    assert body["tool_choice"] == {"type": "none"}


def test_a_summary_goes_back_as_it_came_and_as_text_to_a_model_that_takes_none():
    seal = {"anthropic": {"signature": "x", "encrypted_content": None}}
    summary = Message(
        role=Role.USER,
        parts=[Compaction(text="The code is 4417.", provider_data=seal), Text(text="Hi.")],
        summary=True,
    )
    elsewhere = summary.model_copy(update={"parts": [Compaction(text="The code is 4417.")]})
    haiku = Anthropic(model="claude-haiku-5-5", api_key="unused")
    older = Anthropic(model="claude-haiku-4-5-20251001", api_key="unused")

    sealed = haiku.body(Prompt(messages=[summary]))["messages"][0]["content"]
    plain = haiku.body(Prompt(messages=[elsewhere]))["messages"][0]["content"]
    read = older.body(Prompt(messages=[summary]))["messages"][0]["content"]

    block = {"type": "compaction", "content": "The code is 4417."}
    assert sealed == [{**block, **seal["anthropic"]}, {"type": "text", "text": "Hi."}]
    assert plain == [{"type": "text", "text": "The code is 4417."}]
    assert read == [*plain, {"type": "text", "text": "Hi."}]
    assert haiku.compacts and not older.compacts


async def test_a_summary_asked_for_comes_back_whole_and_is_billed(fold):
    block = {
        "type": "compaction", "content": "The code is 4417.", "encrypted_content": None,
        "signature": "x",
    }
    counted = {
        "type": "compaction", "input_tokens": 6, "cache_read_input_tokens": 60_000,
        "output_tokens": 200,
    }
    nothing = {"input_tokens": 0, "output_tokens": 0}
    events = [
        {"type": "message_start", "message": {"model": "claude-haiku-5-5", "usage": nothing}},
        {"type": "content_block_start", "index": 0, "content_block": block},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "compaction"},
            "usage": {**nothing, "iterations": [counted]},
        },
    ]
    stream = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    sent: list[httpx2.Request] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return httpx2.Response(200, text=stream, headers={"content-type": "text/event-stream"})

    provider = Anthropic(model="claude-haiku-5-5", api_key="unused")
    provider.open(
        httpx2.AsyncClient(base_url=provider.base_url, transport=httpx2.MockTransport(answer)),
    )
    hello = Message(role=Role.USER, parts=[Text(text="hi")])

    reply = await fold(provider, Prompt(messages=[hello], summarize=True))
    summary = Message(role=Role.USER, parts=reply.parts, summary=True)
    await fold(provider, Prompt(messages=[summary, hello]))
    await fold(provider, Prompt(messages=[hello]))

    assert json.loads(sent[0].content)["compaction"] == {"type": "summarize"}
    betas = [request.headers.get("anthropic-beta") for request in sent]
    assert betas == [Anthropic.compacting, Anthropic.compacting, None]
    seal = {"anthropic": {"encrypted_content": None, "signature": "x"}}
    assert reply.parts == [Compaction(text="The code is 4417.", provider_data=seal)]
    assert reply.usage == Usage(input_tokens=6, output_tokens=200, cache_read_tokens=60_000)



def test_a_schema_goes_without_what_structured_outputs_refuse():
    schema = {
        "type": "object",
        "properties": {
            "if": {"type": "string", "format": "phone"},
            "day": {"type": "string", "format": "date"},
            "sky": {"oneOf": [{"type": "string"}, {"type": "null"}]},
        },
        "not": {"required": ["day"]},
        "minProperties": 1,
    }

    assert Anthropic.structured(schema) == {
        "type": "object",
        "properties": {
            "if": {"type": "string"},
            "day": {"type": "string", "format": "date"},
            "sky": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        },
        "additionalProperties": False,
    }
