"""The agent, driven offline by a scripted provider and live by recorded runs.

``Scripted`` streams prepared replies, one per turn, each text in two pieces, and keeps every
prompt it was sent. The weather tools make a task that takes two steps: a city's id must be
looked up before its forecast can be asked for.
"""

import asyncio
import os
from collections.abc import AsyncGenerator
from typing import Annotated, Any

import pytest
from pydantic import Field, SecretStr

from ostro import Agent, tool
from ostro.kernel import BasePlugin, Context, NoConfig
from ostro.lib.exceptions import ProviderError
from ostro.messages import (
    Chunk,
    Message,
    Role,
    StopReason,
    Text,
    Thinking,
    ToolCall,
    ToolResult,
    Usage,
)
from ostro.providers import AnthropicProvider, BaseProvider, OpenAIProvider, Prompt, ProviderPlugin
from ostro.tools import ListTools, RunTool


class Scripted(BaseProvider):
    name: str = "scripted"
    base_url: str = "http://scripted.test"
    replies: list[Message] = Field(default_factory=list)
    prompts: list[Prompt] = Field(default_factory=list)

    async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        self.prompts.append(prompt)
        reply = self.replies[len(self.prompts) - 1]
        yield Chunk(model="scripted")
        for index, part in enumerate(reply.parts):
            if isinstance(part, Text | Thinking):
                yield Chunk(index=index, part=part.model_copy(update={"text": part.text[:1]}))
                yield Chunk(index=index, text=part.text[1:])
            else:
                yield Chunk(index=index, part=part)
        yield Chunk(stop=reply.stop, usage=reply.usage)


class ScriptedPlugin(ProviderPlugin[Scripted]):
    pass


@tool
async def city_id(name: Annotated[str, Field(description="The city's name.")]) -> str:
    """Look up a city's id by its name."""
    return "city_042" if name.lower() == "paris" else "unknown"


@tool
async def forecast(city: Annotated[str, Field(description="The id city_id returned.")]) -> str:
    """Get a city's forecast by the id city_id returns."""
    if city != "city_042":
        raise ValueError(f"No city has the id {city}")
    return "18C and sunny"


class CityTools(BasePlugin[NoConfig]):
    async def apply(self, ctx: Context, config: NoConfig) -> None:
        ctx.on(ListTools, ListTools.offering(city_id))


async def refuse(event: RunTool, proceed) -> ToolResult:
    return ToolResult(call_id=event.call.id, content=[Text(text="denied")], is_error=True)


@pytest.fixture
def weather():
    """Return a function making a weather agent on a provider scripted with ``replies``."""

    def make(*replies: Message, **fields: Any) -> tuple[Agent, Scripted]:
        provider = Scripted(replies=list(replies))
        settings = {"model": "scripted:test", "tools": [city_id, forecast], **fields}
        return Agent(provider=provider, **settings), provider

    return make


def calling(*calls: ToolCall) -> Message:
    return Message(role=Role.ASSISTANT, parts=list(calls), stop=StopReason.TOOL_CALLS)


def answering(text: str, usage: Usage | None = None) -> Message:
    parts: list[Any] = [Text(text=text)]
    return Message(role=Role.ASSISTANT, parts=parts, stop=StopReason.END_TURN, usage=usage)


def asking(text: str) -> Message:
    return Message(role=Role.USER, parts=[Text(text=text)])


async def test_an_agent_runs_tools_until_the_model_answers(weather):
    agent, provider = weather(
        calling(ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')),
        calling(ToolCall(id="2", name="forecast", arguments='{"city": "city_042"}')),
        answering("It is 18C and sunny in Paris."),
    )

    run = await agent.run("What is the forecast in Paris?")

    assert [message.role for message in run.added] == [Role.USER, Role.ASSISTANT] * 3
    assert run.added[2].parts == [ToolResult(call_id="1", content=[Text(text="city_042")])]
    assert run.added[4].parts == [ToolResult(call_id="2", content=[Text(text="18C and sunny")])]
    assert run.text == "It is 18C and sunny in Paris."
    assert provider.prompts[2].messages == run.added[:5]
    assert provider.prompts[0].model == "test"
    assert [spec.name for spec in provider.prompts[0].tools] == ["city_id", "forecast"]


async def test_a_stream_yields_each_piece_as_it_happens(weather):
    thinking = Thinking(text="Find the id.")
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    agent, _ = weather(
        Message(role=Role.ASSISTANT, parts=[thinking, looking], stop=StopReason.TOOL_CALLS),
        answering("Sunny."),
    )

    stream = agent.stream("Is it sunny in Paris?")
    pieces = [piece async for piece in stream]

    assert pieces == [
        Thinking(text="F"),
        Thinking(text="ind the id."),
        looking,
        ToolResult(call_id="1", content=[Text(text="city_042")]),
        Text(text="S"),
        Text(text="unny."),
    ]
    assert stream.text == "Sunny."
    assert stream.added[1].parts == [thinking, looking]


async def test_calls_in_one_reply_answer_together_in_one_message(weather):
    agent, _ = weather(
        calling(
            ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}'),
            ToolCall(id="2", name="city_id", arguments='{"name": "Oslo"}'),
        ),
        answering("Done."),
    )

    run = await agent.run("Find both cities.")

    assert run.added[2].parts == [
        ToolResult(call_id="1", content=[Text(text="city_042")]),
        ToolResult(call_id="2", content=[Text(text="unknown")]),
    ]


async def test_bad_calls_come_back_as_errors_and_the_run_goes_on(weather):
    agent, _ = weather(
        calling(
            ToolCall(id="1", name="radar", arguments="{}"),
            ToolCall(id="2", name="city_id", arguments='{"nam'),
            ToolCall(id="3", name="forecast", arguments='{"city": "city_999"}'),
        ),
        answering("I could not find it."),
    )

    run = await agent.run("What is the forecast in Paris?")

    results = run.added[2].parts
    assert all(isinstance(result, ToolResult) and result.is_error for result in results)
    assert results[2].content == [Text(text="ValueError: No city has the id city_999")]
    assert run.added[-1].stop is StopReason.END_TURN


async def test_a_run_ends_at_max_turns_even_while_the_model_calls_tools(weather):
    looking = calling(ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}'))
    agent, _ = weather(looking, looking, looking, max_turns=2)

    run = await agent.run("What is the forecast in Paris?")

    assert len(run.added) == 5
    assert run.added[-1].role is Role.USER
    assert run.text == ""


async def test_a_run_goes_on_from_history_and_counts_only_its_own_usage(weather):
    agent, provider = weather(
        answering("Hello.", Usage(input_tokens=10, output_tokens=2)),
        answering("Hello again.", Usage(input_tokens=14, output_tokens=3)),
    )

    first = await agent.run("Hi.")
    second = await agent.run("Hi again.", history=first.messages)

    assert provider.prompts[1].messages == [*first.messages, asking("Hi again.")]
    assert second.messages == [*first.messages, *second.added]
    assert second.usage == Usage(input_tokens=14, output_tokens=3)


async def test_instructions_go_first_as_a_system_message(weather):
    agent, provider = weather(answering("Ok."), instructions="Be brief.")

    await agent.run("Hi.")

    brief = Message(role=Role.SYSTEM, parts=[Text(text="Be brief.")])
    assert provider.prompts[0].messages == [brief, asking("Hi.")]


@pytest.mark.parametrize("model", ["nobody:test", "no-provider-prefix"])
async def test_a_model_no_provider_serves_is_refused(weather, model):
    agent, _ = weather(answering("Ok."), model=model)
    loose = Agent(model=model)

    for stranger in (agent, loose):
        with pytest.raises(ProviderError, match="No provider serves"):
            await stranger.run("Hi.")


async def test_in_a_kernel_an_agent_reaches_what_its_plugins_offer(kernel):
    provider = Scripted(
        replies=[
            calling(ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')),
            answering("Found it."),
        ],
    )
    await kernel.load(ScriptedPlugin, provider)
    await kernel.load(CityTools)
    agent = Agent(model="scripted:test", tools=[forecast])

    run = await agent.run("Find Paris.", kernel=kernel)

    assert [spec.name for spec in provider.prompts[0].tools] == ["city_id", "forecast"]
    assert run.added[2].parts == [ToolResult(call_id="1", content=[Text(text="city_042")])]


async def test_an_agents_own_provider_wins_over_a_loaded_one(kernel, weather):
    loaded = Scripted(replies=[answering("From the plugin.")])
    await kernel.load(ScriptedPlugin, loaded)
    agent, own = weather(answering("From the agent."))

    run = await agent.run("Hi.", kernel=kernel)

    assert run.text == "From the agent."
    assert own.prompts and not loaded.prompts


async def test_an_agents_own_tools_reach_only_its_own_runs(kernel, weather):
    equipped, _ = weather(answering("Ok."))
    bare_provider = Scripted(replies=[answering("Ok.")])
    bare = Agent(model="scripted:test", provider=bare_provider)

    await asyncio.gather(equipped.run("Hi.", kernel=kernel), bare.run("Hi.", kernel=kernel))

    assert bare_provider.prompts[0].tools == []


async def test_a_wrapper_on_run_tool_can_refuse_a_call(kernel, weather):
    looking = calling(ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}'))
    agent, _ = weather(looking, answering("Ok."))
    kernel.root.on(RunTool, refuse)

    run = await agent.run("Find Paris.", kernel=kernel)

    denied = ToolResult(call_id="1", content=[Text(text="denied")], is_error=True)
    assert run.added[2].parts == [denied]


@pytest.mark.parametrize("model", ["anthropic:claude-opus-5-5", "openai:gpt-5.4-nano"])
async def test_an_agent_with_two_tools_finishes_a_two_step_task(recorded, model):
    name = model.partition(":")[0]
    if name == "anthropic":
        provider = AnthropicProvider(api_key=SecretStr(os.environ.get("ANTHROPIC_API_KEY", "x")))
    else:
        provider = OpenAIProvider(api_key=SecretStr(os.environ.get("OPENAI_API_KEY", "x")))
    provider.open(recorded(f"{name}_two_tools", provider.base_url))
    forecaster = Agent(
        model=model,
        provider=provider,
        instructions="Answer with the tools. Look up a city's id before its forecast.",
        tools=[city_id, forecast],
    )

    run = await forecaster.run("What is the forecast in Paris?")

    parts = [part for message in run.added for part in message.parts]
    called = [part.name for part in parts if isinstance(part, ToolCall)]
    assert called == ["city_id", "forecast"]
    assert run.added[-1].stop is StopReason.END_TURN
    assert "18" in run.text
