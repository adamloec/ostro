"""Tools and the agent loop, driven offline by a scripted provider and live by recorded runs.

``Scripted`` streams prepared replies, one per turn, and keeps every prompt it was sent. The
weather tools make a task that takes two steps: a city's id must be looked up before its
forecast can be asked for.
"""

import os
from collections.abc import AsyncGenerator
from functools import partial

import pytest
from pydantic import BaseModel, Field, SecretStr

from ostro.agent import Agent, ListTools, RunTool, Streamed, Tool
from ostro.kernel import BasePlugin, Context, NoConfig
from ostro.lib.exceptions import ProviderError
from ostro.messages import Chunk, Message, Role, StopReason, Text, ToolCall, ToolResult
from ostro.providers import AnthropicProvider, BaseProvider, OpenAIProvider, Prompt, ProviderFor


class EchoArgs(BaseModel):
    words: str = Field(description="What to say back.")


async def echo(arguments: EchoArgs) -> str:
    return arguments.words


async def explode(arguments: EchoArgs) -> str:
    raise ValueError("the echo broke")


@pytest.fixture
def make_tool():
    """Return a function making a tool named ``name`` around ``function``."""

    def make(name: str = "echo", function=echo) -> Tool:
        return Tool(name, "Say the words back.", EchoArgs, function)

    return make


async def test_a_tool_runs_with_its_validated_arguments(make_tool):
    echoer = make_tool()

    result = await echoer.run(ToolCall(id="1", name="echo", arguments='{"words": "hi"}'))

    assert result == ToolResult(call_id="1", content=[Text(text="hi")])


async def test_invalid_arguments_come_back_as_an_error_the_model_can_read(make_tool):
    echoer = make_tool()

    result = await echoer.run(ToolCall(id="1", name="echo", arguments='{"wor'))

    assert result.is_error
    assert "The arguments are invalid" in result.content[0].text


async def test_a_failing_function_comes_back_as_an_error_the_model_can_read(make_tool):
    exploder = make_tool(function=explode)

    result = await exploder.run(ToolCall(id="1", name="echo", arguments='{"words": "hi"}'))

    assert result == ToolResult(
        call_id="1", content=[Text(text="ValueError: the echo broke")], is_error=True,
    )


async def test_a_tool_describes_its_parameters_as_json_schema(make_tool):
    echoer = make_tool()

    spec = echoer.spec()

    assert spec.parameters["properties"]["words"]["description"] == "What to say back."
    assert spec.parameters["required"] == ["words"]


async def test_tools_offered_in_a_scope_are_listed_for_that_run_alone(kernel, make_tool):
    kernel.root.on(ListTools, ListTools.offering(make_tool("everywhere")))

    async with kernel.root.scope() as run:
        run.on(ListTools, ListTools.offering(make_tool("only_here")))
        in_run = await run.call(ListTools(), ListTools.nothing)
    elsewhere = await kernel.root.call(ListTools(), ListTools.nothing)

    assert [tool.name for tool in in_run] == ["everywhere", "only_here"]
    assert [tool.name for tool in elsewhere] == ["everywhere"]


async def test_a_call_to_an_unknown_tool_comes_back_as_an_error():
    result = await RunTool.execute(RunTool(call=ToolCall(id="1", name="radar"), tool=None))

    missing = Text(text="No tool is named radar")
    assert result == ToolResult(call_id="1", content=[missing], is_error=True)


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
            yield Chunk(index=index, part=part)
        yield Chunk(stop=reply.stop)


class CityArgs(BaseModel):
    name: str = Field(description="The city's name.")


class ForecastArgs(BaseModel):
    city_id: str = Field(description="The id the city_id tool returned.")


async def city_id(arguments: CityArgs) -> str:
    return "city_042" if arguments.name.lower() == "paris" else "unknown"


async def forecast(arguments: ForecastArgs) -> str:
    if arguments.city_id != "city_042":
        raise ValueError(f"No city has the id {arguments.city_id}")
    return "18C and sunny"


async def refuse(event: RunTool, proceed) -> ToolResult:
    return ToolResult(call_id=event.call.id, content=[Text(text="denied")], is_error=True)


class WeatherTools(BasePlugin[NoConfig]):
    async def apply(self, ctx: Context, config: NoConfig) -> None:
        ctx.on(
            ListTools,
            ListTools.offering(
                Tool("city_id", "Look up a city's id by its name.", CityArgs, city_id),
                Tool(
                    "forecast",
                    "Get a city's forecast by the id city_id returns.",
                    ForecastArgs,
                    forecast,
                ),
            ),
        )


@pytest.fixture
async def agent(kernel) -> Agent:
    """Load the weather tools, and return an agent on the scripted provider."""
    await kernel.load(WeatherTools)
    return Agent(model="scripted:test")


@pytest.fixture
def scripted(kernel):
    """Return a function that answers for ``scripted:`` models with prepared replies."""

    def make(*replies: Message) -> Scripted:
        provider = Scripted(replies=list(replies))
        kernel.root.on(ProviderFor, provider.answer)
        return provider

    return make


@pytest.fixture
def question() -> Message:
    return Message(role=Role.USER, parts=[Text(text="What is the forecast in Paris?")])


def calling(*calls: ToolCall) -> Message:
    return Message(role=Role.ASSISTANT, parts=list(calls), stop=StopReason.TOOL_CALLS)


def answering(text: str) -> Message:
    return Message(role=Role.ASSISTANT, parts=[Text(text=text)], stop=StopReason.END_TURN)


async def test_an_agent_runs_tools_until_the_model_answers(kernel, agent, scripted, question):
    provider = scripted(
        calling(ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')),
        calling(ToolCall(id="2", name="forecast", arguments='{"city_id": "city_042"}')),
        answering("It is 18C and sunny in Paris."),
    )

    async with kernel.root.scope() as run:
        added = await agent.run(run, [question])

    assert [message.role for message in added] == [Role.ASSISTANT, Role.USER] * 2 + [Role.ASSISTANT]
    assert added[1].parts == [ToolResult(call_id="1", content=[Text(text="city_042")])]
    assert added[3].parts == [ToolResult(call_id="2", content=[Text(text="18C and sunny")])]
    assert provider.prompts[2].messages == [question, *added[:4]]
    assert provider.prompts[0].model == "test"
    assert [tool.name for tool in provider.prompts[0].tools] == ["city_id", "forecast"]


async def test_calls_in_one_reply_answer_together_in_one_message(kernel, agent, scripted, question):
    scripted(
        calling(
            ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}'),
            ToolCall(id="2", name="city_id", arguments='{"name": "Oslo"}'),
        ),
        answering("Done."),
    )

    async with kernel.root.scope() as run:
        added = await agent.run(run, [question])

    assert added[1].parts == [
        ToolResult(call_id="1", content=[Text(text="city_042")]),
        ToolResult(call_id="2", content=[Text(text="unknown")]),
    ]


async def test_bad_calls_come_back_as_errors_and_the_run_goes_on(kernel, agent, scripted, question):
    scripted(
        calling(
            ToolCall(id="1", name="radar", arguments="{}"),
            ToolCall(id="2", name="city_id", arguments='{"nam'),
            ToolCall(id="3", name="forecast", arguments='{"city_id": "city_999"}'),
        ),
        answering("I could not find it."),
    )

    async with kernel.root.scope() as run:
        added = await agent.run(run, [question])

    results = added[1].parts
    assert all(isinstance(result, ToolResult) and result.is_error for result in results)
    assert results[2].content == [Text(text="ValueError: No city has the id city_999")]
    assert added[-1].stop is StopReason.END_TURN


async def test_a_run_ends_at_max_turns_even_while_the_model_calls_tools(
    kernel, agent, scripted, question,
):
    looking = calling(ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}'))
    scripted(looking, looking, looking)

    limited = agent.model_copy(update={"max_turns": 2})

    async with kernel.root.scope() as run:
        added = await limited.run(run, [question])

    assert len(added) == 4
    assert added[-1].role is Role.USER


async def test_a_wrapper_on_run_tool_can_refuse_a_call(kernel, agent, scripted, question):
    looking = calling(ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}'))
    scripted(looking, answering("Ok."))
    kernel.root.on(RunTool, refuse)

    async with kernel.root.scope() as run:
        added = await agent.run(run, [question])

    assert added[1].parts == [ToolResult(call_id="1", content=[Text(text="denied")], is_error=True)]


async def test_streamed_chunks_reach_only_the_runs_own_listeners(kernel, agent, scripted, question):
    scripted(answering("Hi."))
    heard: list[Chunk] = []
    elsewhere: list[Chunk] = []

    async with kernel.root.scope() as run, kernel.root.scope() as other:
        run.on(Streamed, partial(record, heard))
        other.on(Streamed, partial(record, elsewhere))
        await agent.run(run, [question])

    assert heard and not elsewhere
    assert heard[-1].stop is StopReason.END_TURN


async def record(chunks: list[Chunk], signal: Streamed) -> None:
    chunks.append(signal.chunk)


@pytest.mark.parametrize("model", ["nobody:test", "no-provider-prefix"])
async def test_a_model_without_a_loaded_provider_is_refused(kernel, agent, question, model):
    stranger = agent.model_copy(update={"model": model})

    async with kernel.root.scope() as run:
        with pytest.raises(ProviderError, match="No provider is loaded"):
            await stranger.run(run, [question])


@pytest.mark.parametrize("model", ["anthropic:claude-opus-5-5", "openai:gpt-5.4-nano"])
async def test_an_agent_with_two_tools_finishes_a_two_step_task(kernel, agent, recorded, model):
    name = model.partition(":")[0]
    if name == "anthropic":
        provider = AnthropicProvider(api_key=SecretStr(os.environ.get("ANTHROPIC_API_KEY", "x")))
    else:
        provider = OpenAIProvider(api_key=SecretStr(os.environ.get("OPENAI_API_KEY", "x")))
    provider.open(recorded(f"{name}_two_tools", provider.base_url))
    kernel.root.on(ProviderFor, provider.answer)
    forecaster = Agent(
        model=model, instructions="Answer with the tools. Look up a city's id before its forecast.",
    )
    question = Message(role=Role.USER, parts=[Text(text="What is the forecast in Paris?")])

    async with kernel.root.scope() as run:
        added = await forecaster.run(run, [question])

    parts = [part for message in added for part in message.parts]
    called = [part.name for part in parts if isinstance(part, ToolCall)]
    answer = "".join(part.text for part in added[-1].parts if isinstance(part, Text))
    assert called == ["city_id", "forecast"]
    assert added[-1].stop is StopReason.END_TURN
    assert "18" in answer


async def test_instructions_go_first_as_a_system_message(kernel, agent, scripted, question):
    provider = scripted(answering("Ok."))
    briefed = agent.model_copy(update={"instructions": "Be brief."})

    async with kernel.root.scope() as run:
        await briefed.run(run, [question])

    brief = Message(role=Role.SYSTEM, parts=[Text(text="Be brief.")])
    assert provider.prompts[0].messages == [brief, question]


async def test_an_agent_uses_only_the_tools_it_names(kernel, agent, scripted, question):
    provider = scripted(
        calling(ToolCall(id="1", name="forecast", arguments='{"city_id": "city_042"}')),
        answering("Ok."),
    )
    restricted = agent.model_copy(update={"tools": ["city_id"]})

    async with kernel.root.scope() as run:
        added = await restricted.run(run, [question])

    missing = Text(text="No tool is named forecast")
    assert [tool.name for tool in provider.prompts[0].tools] == ["city_id"]
    assert added[1].parts == [ToolResult(call_id="1", content=[missing], is_error=True)]
