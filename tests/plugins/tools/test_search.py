"""Tool search: a run's tools stay out of the requests until the model finds them."""

from ostro import Agent, tool
from ostro.messages import Text, ToolCall, ToolResult
from ostro.plugins.tools import ToolSearch, ToolSearchConfig
from tests.scripted import Scripted, answering, calling


@tool
async def city_id(name: str) -> str:
    """Find a city's id by its name."""
    return "city_042"


@tool
async def forecast(city: str) -> str:
    """Get the weather forecast for a city id."""
    return "18C and sunny"


@tool
async def stock_price(ticker: str) -> str:
    """Get a company's share price."""
    return "$42"


@tool
async def clock() -> str:
    """Tell the time."""
    return "noon"


async def test_tools_come_into_view_only_once_a_search_finds_them(kernel):
    await kernel.load(ToolSearch, ToolSearchConfig(visible=["clock"]))
    searching = ToolCall(id="1", name="search_tools", arguments='{"query": "weather forecast"}')
    forecasting = ToolCall(id="2", name="forecast", arguments='{"city": "city_042"}')
    replies = [calling(searching), calling(forecasting), answering("18C and sunny.")]
    provider = Scripted(replies=replies)
    agent = Agent(provider=provider, tools=[city_id, forecast, stock_price, clock])

    run = await agent.run("What's the weather?", kernel=kernel)

    offered = [[spec.name for spec in prompt.tools] for prompt in provider.prompts]
    assert offered[0] == ["clock", "search_tools"]
    assert offered[1] == ["forecast", "clock", "search_tools"]
    listed = "- forecast: Get the weather forecast for a city id."
    found = Text(text=f"These tools can be called now:\n{listed}")
    assert run.added[2].parts == [ToolResult(call_id="1", content=[found])]
    assert run.added[4].parts == [ToolResult(call_id="2", content=[Text(text="18C and sunny")])]


async def test_a_search_that_finds_nothing_says_so(kernel):
    await kernel.load(ToolSearch)
    searching = ToolCall(id="1", name="search_tools", arguments='{"query": "translate"}')
    provider = Scripted(replies=[calling(searching), answering("I can't.")])
    agent = Agent(provider=provider, tools=[city_id, forecast])

    run = await agent.run("Translate this.", kernel=kernel)

    said = Text(text="No tool matches 'translate'. Try other words.")
    assert run.added[2].parts == [ToolResult(call_id="1", content=[said])]
    assert [spec.name for spec in provider.prompts[1].tools] == ["search_tools"]
