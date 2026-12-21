import json
import os

import httpx2
import pytest

from ostro.lib.exceptions import ProviderError
from ostro.messages import (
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
from ostro.providers import Effort, OpenAIChat, Prompt, ToolSpec


@pytest.fixture
def openai(recorded):
    """Return a function giving a Chat Completions provider replaying, or recording, a cassette."""

    def make(cassette: str) -> OpenAIChat:
        key = os.environ.get("OPENAI_API_KEY", "replayed")
        provider = OpenAIChat(model="gpt-5.4-nano", api_key=key)
        provider.open(recorded(f"openai_chat_{cassette}", provider.base_url))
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


async def test_a_text_reply_streams_into_a_text_part(openai, fold):
    prompt = Prompt(
        messages=[
            Message(role=Role.SYSTEM, parts=[Text(text="Answer with one word.")]),
            Message(role=Role.USER, parts=[Text(text="What is the capital of France?")]),
        ],
    )

    reply = await fold(openai("text"), prompt)

    assert "Paris" in "".join(part.text for part in reply.parts if isinstance(part, Text))
    assert reply.stop is StopReason.END_TURN
    assert reply.model is not None and reply.model.startswith("gpt-5.4-nano")
    assert reply.usage is not None and reply.usage.output_tokens > 0


async def test_a_tool_result_goes_back_and_the_model_answers_with_it(openai, fold, weather):
    messages = [
        Message(role=Role.SYSTEM, parts=[Text(text="Use tools when they help.")]),
        Message(role=Role.USER, parts=[Text(text="What is the weather in Paris right now?")]),
    ]
    first = await fold(
        openai("tool_call"), Prompt(messages=messages, tools=[weather]),
    )
    call = next(part for part in first.parts if isinstance(part, ToolCall))

    assert first.stop is StopReason.TOOL_CALLS
    assert call.name == "weather"
    assert json.loads(call.arguments)["city"] == "Paris"

    result = ToolResult(call_id=call.id, content=[Text(text="18C and sunny")])
    messages += [first, Message(role=Role.USER, parts=[result])]
    second = await fold(
        openai("tool_result"), Prompt(messages=messages, tools=[weather]),
    )

    assert second.stop is StopReason.END_TURN
    assert "18" in "".join(part.text for part in second.parts if isinstance(part, Text))


async def test_reasoning_a_local_server_streams_arrives_as_thinking(fold):
    stream = "".join(
        f"data: {json.dumps(event)}\n\n"
        for event in [
            {"model": "qwen3", "choices": [{"delta": {"reasoning_content": "Two plus "}}]},
            {"choices": [{"delta": {"reasoning_content": "two is four."}}]},
            {"choices": [{"delta": {"content": "4"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 7}},
        ]
    ) + "data: [DONE]\n\n"
    transport = httpx2.MockTransport(lambda request: httpx2.Response(200, text=stream))
    ollama = OpenAIChat(name="ollama", model="qwen3", base_url="http://localhost:11434/v1")
    ollama.open(httpx2.AsyncClient(base_url=ollama.base_url, transport=transport))
    prompt = Prompt(messages=[Message(role=Role.USER, parts=[Text(text="2+2?")])])

    reply = await fold(ollama, prompt)

    assert reply.parts == [Thinking(text="Two plus two is four."), Text(text="4")]
    assert reply.usage == Usage(input_tokens=9, output_tokens=7)
    assert reply.model == "qwen3"


async def test_a_prompt_becomes_the_chat_completions_body():
    provider = OpenAIChat(model="gpt-5.4-nano")
    prompt = Prompt(
        messages=[
            Message(role=Role.SYSTEM, parts=[Text(text="Be brief.")]),
            Message(
                role=Role.ASSISTANT,
                parts=[
                    Thinking(text="dropped"),
                    ToolCall(id="call_1", name="weather", arguments='{"city": "Paris"}'),
                ],
            ),
            Message(
                role=Role.USER,
                parts=[
                    ToolResult(call_id="call_1", content=[Text(text="18C")]),
                    Text(text="And this?"),
                    File(media_type="image/png", data=b"\x89PNG"),
                ],
            ),
        ],
        max_tokens=500,
    )

    body = provider.body(prompt)

    assert body["messages"] == [
        {"role": "system", "content": "Be brief."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "weather", "arguments": '{"city": "Paris"}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "18C"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "And this?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw=="}},
            ],
        },
    ]
    assert body["max_completion_tokens"] == 500
    assert body["stream_options"] == {"include_usage": True}
    assert "response_format" not in body


def test_a_tools_files_follow_its_text_in_a_message_of_their_own():
    picture = File(media_type="image/png", data=b"\x89PNG")
    result = ToolResult(call_id="1", content=[Text(text="Taken."), picture])
    provider = OpenAIChat(model="gpt-4.1-mini", api_key="unused")

    entries = provider.entries(Message(role=Role.USER, parts=[result]))

    assert entries == [
        {"role": "tool", "tool_call_id": "1", "content": "Taken."},
        {"role": "user", "content": [provider.content(picture)]},
    ]


async def test_an_output_schema_becomes_the_response_format():
    provider = OpenAIChat(model="gpt-5.4-nano")
    schema = {"type": "object", "properties": {"city": {"type": "string"}}}
    hello = Message(role=Role.USER, parts=[Text(text="hi")])

    body = provider.body(Prompt(messages=[hello], output=schema))

    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "output", "schema": schema},
    }


async def test_an_error_status_raises_with_the_providers_message():
    transport = httpx2.MockTransport(
        lambda request: httpx2.Response(401, json={"error": {"message": "bad key"}}),
    )
    provider = OpenAIChat(model="gpt-5.4-nano")
    provider.open(httpx2.AsyncClient(base_url=provider.base_url, transport=transport))
    hello = Message(role=Role.USER, parts=[Text(text="hi")])
    prompt = Prompt(messages=[hello])

    with pytest.raises(ProviderError, match="bad key") as raised:
        async for _ in provider.stream(prompt):
            pass

    assert raised.value.context["status"] == 401



def test_sampling_is_sent_and_caching_needs_nothing():
    provider = OpenAIChat(model="gpt-5.4-nano")
    hello = Message(role=Role.USER, parts=[Text(text="hi")])

    body = provider.body(Prompt(messages=[hello], cache=True, temperature=0.2, top_p=0.9))

    assert (body["temperature"], body["top_p"]) == (0.2, 0.9)
    assert "cache_control" not in body


def test_tools_off_keeps_them_and_asks_for_no_call():
    provider = OpenAIChat(model="gpt-5.4-nano")
    hello = Message(role=Role.USER, parts=[Text(text="hi")])
    look = ToolSpec(name="look", description="Look.")

    body = provider.body(Prompt(messages=[hello], tools=[look], use_tools=False))

    assert [tool["function"]["name"] for tool in body["tools"]] == ["look"]
    assert body["tool_choice"] == "none"


def test_effort_is_never_sent():
    provider = OpenAIChat(model="gpt-5.4-nano")
    hello = Message(role=Role.USER, parts=[Text(text="hi")])
    look = ToolSpec(name="look", description="Look.")

    alone = provider.body(Prompt(messages=[hello], effort=Effort.LOW))
    tooled = provider.body(Prompt(messages=[hello], tools=[look], effort=Effort.LOW))

    assert "reasoning_effort" not in alone and "reasoning_effort" not in tooled
