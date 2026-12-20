"""Adaptive effort: each request's effort comes from where the run stands."""

from ostro import Agent, tool
from ostro.messages import ToolCall
from ostro.plugins.tuning import AdaptiveEffort
from ostro.providers import Effort, Settings
from tests.scripted import Scripted, answering, calling


@tool
async def city_id(name: str) -> str:
    """Find a city's id."""
    if name != "Paris":
        raise ValueError(f"No city is named {name}")
    return "city_042"


def asked(provider: Scripted) -> list[Effort | None]:
    """The effort each request was sent with."""
    return [prompt.effort for prompt in provider.prompts]


async def test_the_first_reply_plans_hard_and_routine_steps_go_light(kernel):
    await kernel.load(AdaptiveEffort())
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    provider = Scripted(replies=[calling(looking), answering("city_042.")])

    await Agent(provider=provider, tools=[city_id]).run("Find Paris.", kernel=kernel)

    assert asked(provider) == [Effort.HIGH, Effort.LOW]


async def test_a_failed_call_brings_the_effort_back_up(kernel):
    await kernel.load(AdaptiveEffort())
    wrong = ToolCall(id="1", name="city_id", arguments='{"name": "Pariss"}')
    right = ToolCall(id="2", name="city_id", arguments='{"name": "Paris"}')
    provider = Scripted(replies=[calling(wrong), calling(right), answering("city_042.")])

    await Agent(provider=provider, tools=[city_id]).run("Find Paris.", kernel=kernel)

    assert asked(provider) == [Effort.HIGH, Effort.HIGH, Effort.LOW]


async def test_an_effort_the_agent_names_is_kept(kernel):
    await kernel.load(AdaptiveEffort())
    provider = Scripted(replies=[answering("Hi.")])
    agent = Agent(provider=provider, settings=Settings(effort=Effort.MEDIUM))

    await agent.run("Hello.", kernel=kernel)

    assert asked(provider) == [Effort.MEDIUM]
