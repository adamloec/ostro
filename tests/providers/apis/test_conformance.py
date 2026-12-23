"""Conformance: every provider passes the same tests, each with its reference model.

A provider lists what its API does natively in ``capabilities``. The offline tests check that
a setting changes the request only where the provider lists it, and is left out where it does
not. The recorded tests check, against each provider's real API, that every capability it lists
works, and that a run of each kind finishes. A test of a capability a provider does not list is
skipped for it. A new provider is ready when it passes all of them.
"""

import json
import math
import os
import struct
import zlib
from collections.abc import Callable
from typing import Any, ClassVar

import pytest
from pydantic import BaseModel

from ostro import (
    Agent,
    File,
    Message,
    Role,
    Run,
    StopReason,
    Text,
    Thinking,
    ToolCall,
    ToolResult,
    tool,
)
from ostro.providers import (
    VLLM,
    Anthropic,
    BaseProvider,
    Capability,
    Effort,
    OpenAI,
    OpenAIChat,
    Prompt,
    Settings,
    ToolSpec,
)

type Kind = type[Anthropic] | type[OpenAI] | type[OpenAIChat] | type[VLLM]
"""A provider class under test."""


class Report(BaseModel):
    """A city's weather."""

    city: str
    celsius: int


class Reference:
    """The providers under test.

    Attributes:
        models: Each provider, its reference model, and the environment variable of its key.
        settings: What else a provider is made with. Qwen3.5-4B thinks for minutes when it may.
        embedding: The embedding model a provider that lists embedding is tested with.
    """

    models: ClassVar[dict[str, tuple[Kind, str, str]]] = {
        "anthropic": (Anthropic, "claude-haiku-5-5", "ANTHROPIC_API_KEY"),
        "openai": (OpenAI, "gpt-5.4-nano", "OPENAI_API_KEY"),
        "openai_chat": (OpenAIChat, "gpt-4.1-mini", "OPENAI_API_KEY"),
        "vllm": (VLLM, "mlx-community/Qwen3.5-4B-MLX-4bit", "VLLM_API_KEY"),
    }
    settings: ClassVar[dict[str, dict[str, Any]]] = {"vllm": {"thinking": False}}
    embedding: ClassVar[str] = "text-embedding-3-small"


@tool
async def city_id(name: str) -> str:
    """Find a city's id by its name. A forecast takes the id, not the name."""
    ids = {"paris": "city_042", "oslo": "city_007"}
    if name.lower() not in ids:
        raise ValueError(f"No city is named {name}")
    return ids[name.lower()]


@tool
async def forecast(city: str) -> str:
    """Get today's forecast for a city, by the id city_id returns."""
    forecasts = {"city_042": "18C and sunny", "city_007": "-4C and snowing"}
    if city not in forecasts:
        raise ValueError(f"No city has the id {city}. Find it with city_id first.")
    return forecasts[city]


@tool
async def order_status(order_id: str) -> str:
    """Look up where an order is."""
    if order_id != "ORD-0012":
        raise ValueError(
            f"No order has the id {order_id!r}. An order's id is ORD- and its number in four "
            "digits: order 42 is ORD-0042.",
        )
    return "Shipped on December 18, arriving December 22."


@pytest.fixture(params=list(Reference.models))
def make(request, recorded) -> Callable[..., BaseProvider]:
    """Return a function giving each provider, with its reference model, on one cassette.

    Given a capability the provider does not list, it skips the test instead. Given a model,
    it asks for that one in place of the reference model.
    """
    kind, model, variable = Reference.models[request.param]

    def provider(
        test: str, needs: Capability | None = None, asking: str | None = None,
    ) -> BaseProvider:
        if needs is not None and needs not in kind.capabilities:
            pytest.skip(f"{kind.__name__} does not list {needs}")
        made = kind(
            model=asking or model,
            api_key=os.environ.get(variable, "replayed"),
            **Reference.settings.get(request.param, {}),
        )
        made.open(recorded(f"conformance_{request.param}_{test}", made.base_url))
        return made

    return provider


@pytest.mark.parametrize(
    ("capability", "settings"),
    [
        (Capability.EFFORT, {"effort": Effort.LOW}),
        (Capability.READABLE_THINKING, {"show_thinking": True}),
        (Capability.SAMPLING, {"temperature": 0.5, "top_p": 0.9}),
        (Capability.STOP_SEQUENCES, {"stop_sequences": ["END"]}),
        (Capability.STRUCTURED_OUTPUT, {"output": Report.model_json_schema()}),
        (Capability.COMPACTION, {"summarize": True}),
    ],
)
@pytest.mark.parametrize("name", list(Reference.models))
def test_a_setting_changes_the_request_only_where_the_provider_lists_it(
    name, capability, settings,
):
    kind, model, _ = Reference.models[name]
    provider = kind(model=model, api_key="unused")
    hello = Message(role=Role.USER, parts=[Text(text="hi")])
    tools = [ToolSpec(name="look", description="Look.")]

    plain = provider.body(Prompt(messages=[hello], tools=tools))
    asked = provider.body(Prompt(messages=[hello], tools=tools, **settings))

    assert (plain != asked) == (capability in provider.capabilities)


@pytest.mark.parametrize("name", list(Reference.models))
def test_a_results_data_is_not_sent_to_the_model(name):
    kind, model, _ = Reference.models[name]
    looking = Message(role=Role.ASSISTANT, parts=[ToolCall(id="1", name="look")])
    result = ToolResult(call_id="1", content=[Text(text="3 overdue")], data={"row": "INV-7"})
    messages = [looking, Message(role=Role.USER, parts=[result])]

    body = json.dumps(kind(model=model, api_key="unused").body(Prompt(messages=messages)))

    assert "3 overdue" in body and "INV-7" not in body


@pytest.fixture
def red() -> File:
    """Return a picture that is red all over."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        checked = kind + data
        return struct.pack(">I", len(data)) + checked + struct.pack(">I", zlib.crc32(checked))

    size, rows = struct.pack(">2I5B", 512, 512, 8, 2, 0, 0, 0), (b"\0" + b"\xff\0\0" * 512) * 512
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", size)
    data += chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return File(media_type="image/png", data=data)


async def test_a_prompt_shows_the_model_an_image(make, red):
    agent = Agent(provider=make("image"))

    run = await agent.run([Text(text="Name this color in one word."), red])

    assert any(shade in run.text.lower() for shade in ("red", "crimson", "scarlet"))


async def test_a_tool_shows_the_model_an_image(make, red):
    @tool
    async def swatch() -> list[Text | File]:
        """Return a picture of the color the user picked."""
        return [Text(text="The picture is attached."), red]

    agent = Agent(provider=make("tool_image"), tools=[swatch])

    run = await agent.run("Call swatch. What color is the picture? Answer with the color only.")

    assert "red" in run.text.lower()


async def test_an_answer_fits_a_json_schema_with_rules_the_api_does_not_take(make):
    schema = {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "celsius": {"type": "integer"},
            "unit": {"type": "string"},
        },
        "required": ["city"],
        "if": {"required": ["celsius"]},
        "then": {"required": ["unit"]},
    }
    agent = Agent[Any](provider=make("schema"), output=schema)

    run = await agent.run("Paris is 18 degrees Celsius and sunny.")

    assert run.output["city"] == "Paris" and run.output["unit"]


@pytest.mark.parametrize("media_type", ["text/csv", "application/json"])
async def test_a_prompt_gives_the_model_a_text_file_to_read(make, media_type):
    data = {"text/csv": b"name,code\nAda,4417\n", "application/json": b'{"Ada": 4417}'}[media_type]
    agent = Agent(provider=make(f"file_{media_type.split('/')[1]}"))

    run = await agent.run(
        [Text(text="What is Ada's code?"), File(media_type=media_type, data=data, name="codes")],
    )

    assert "4417" in run.text


async def test_a_reply_streams_text(make):
    agent = Agent(provider=make("text"))

    run = agent.stream("Reply with the single word: ready")
    pieces = [piece async for piece in run]

    assert any(isinstance(piece, Text) for piece in pieces)
    assert "ready" in run.text.lower()


async def test_tools_run_in_turn_until_the_answer(make):
    agent = Agent(provider=make("tools"), tools=[city_id, forecast])

    run = await agent.run("What is the weather in Paris today?")

    assert "18" in run.text


async def test_a_tool_error_reaches_the_model_and_it_replies(make):
    agent = Agent(
        provider=make("tool_error"),
        instructions="Use the tools to answer, and never ask the user for anything.",
        tools=[order_status],
    )

    run = await agent.run("Where is my order 12?")

    failed = [
        index
        for index, message in enumerate(run.added)
        for part in message.parts
        if isinstance(part, ToolResult) and part.is_error
    ]
    assert failed and any(message.role is Role.ASSISTANT for message in run.added[failed[0]:])


async def test_the_answer_fits_the_output_type(make):
    agent = Agent(provider=make("output"), tools=[city_id, forecast], output=Report)

    run = await agent.run("Report the weather in Oslo, by the city's name.")

    assert run.output == Report(city="Oslo", celsius=-4)


async def test_every_listed_setting_is_accepted_beside_tools(make):
    provider = make("settings")
    listed = provider.capabilities
    settings = Settings(
        max_tokens=4000,
        effort=Effort.LOW if Capability.EFFORT in listed else None,
        show_thinking=Capability.READABLE_THINKING in listed,
        temperature=0.5 if Capability.SAMPLING in listed else None,
        stop_sequences=["ZZZZ"] if Capability.STOP_SEQUENCES in listed else [],
        cache=Capability.PROMPT_CACHE in listed,
    )
    agent = Agent(provider=provider, tools=[city_id, forecast], settings=settings)

    run = await agent.run("What is the weather in Paris today?")

    assert "18" in run.text


async def test_thinking_shows_when_asked(make):
    provider = make("thinking", Capability.READABLE_THINKING)
    settings = Settings(effort=Effort.HIGH, show_thinking=True)
    agent = Agent(provider=provider, settings=settings)

    run = await agent.run(
        "Three friends split a bill. Ana pays twice what Ben pays, Ben pays $6 more than Cal, "
        "and together they pay $54. How much does each pay? Work it out step by step.",
    )

    thoughts = [part for part in run.added[-1].parts if isinstance(part, Thinking)]
    assert any(thought.text for thought in thoughts)
    assert "30" in run.text and "15" in run.text and "9" in run.text


async def test_a_repeated_prompt_is_read_from_the_cache(make):
    provider = make("cache", Capability.PROMPT_CACHE)
    rules = " ".join(f"Rule {number}: answer plainly and briefly." for number in range(400))
    agent = Agent(provider=provider, instructions=rules, settings=Settings(cache=True))

    await agent.run("Reply with the single word: one")
    again = await agent.run("Reply with the single word: one")

    assert again.usage.cache_read_tokens > 0


async def test_a_stop_sequence_ends_the_reply(make):
    provider = make("stop", Capability.STOP_SEQUENCES)
    agent = Agent(provider=provider, settings=Settings(stop_sequences=["7"]))

    run = await agent.run("Count from 1 to 12, one number a line, and nothing else.")

    assert "6" in run.text and "8" not in run.text
    assert run.added[-1].stop in (StopReason.STOP_SEQUENCE, StopReason.END_TURN)


async def test_a_compacted_conversation_still_knows_what_came_before(make):
    provider = make("compaction")
    log = "\n".join(
        f"Line {number}: the archive notes that shelf {number % 97} holds box {number * 7 % 1013}."
        for number in range(400)
    )
    agent = Agent(provider=provider, compact_at_tokens=8_000)

    first = await agent.run(
        f"Here is the archive log.\n\n{log}\n\nRemember this for later: the reset code for the "
        "X200 router is 4417. Reply with the single word: noted",
    )
    second = await agent.run(
        "What is the reset code for the X200 router? Reply with the code only.",
        history=first.messages,
    )

    summary, prompt, answer = second.added
    assert summary.summary and "4417" in answer.text
    assert summary.usage is not None and summary.usage.cache_read_tokens > 5_000
    assert second.window == [summary, prompt, answer]
    assert summary.text.endswith(Run.cut_short) and "4417" not in summary.text


async def test_texts_turn_into_vectors_that_put_alike_texts_close(make):
    provider = make("embedding", Capability.EMBEDDING, Reference.embedding)

    embedded = await provider.embed(
        ["A cat sat on the mat.", "A kitten lay on the rug.", "Quarterly tax filing deadlines."],
        dimensions=256,
    )

    cat, kitten, tax = embedded.vectors
    assert len(cat) == len(kitten) == len(tax) == 256
    assert math.sumprod(cat, kitten) > math.sumprod(cat, tax)
    assert embedded.usage is not None and embedded.usage.input_tokens > 0
