"""Inherited history: the model is told when other models wrote earlier replies."""

from ostro import Agent
from ostro.messages import Message, Role, Text
from ostro.plugins.context import InheritedHistory
from tests.scripted import Scripted, answering


def earlier(model: str) -> list[Message]:
    """A question, and an answer ``model`` wrote."""
    asked = Message(role=Role.USER, parts=[Text(text="Plan my trip.")])
    answered = Message(role=Role.ASSISTANT, parts=[Text(text="I'll book Paris.")], model=model)
    return [asked, answered]


async def test_a_request_holding_another_models_reply_starts_with_a_note(kernel):
    await kernel.load(InheritedHistory())
    provider = Scripted(model="claude-opus-5-5", replies=[answering("Checking.")])
    agent = Agent(provider=provider)

    await agent.run("Go on.", history=earlier("gpt-5.4-nano"), kernel=kernel)

    first = provider.prompts[0].messages[0]
    assert first.role is Role.SYSTEM and "(gpt-5.4-nano)" in first.text


async def test_the_models_own_replies_and_its_snapshots_need_no_note(kernel):
    await kernel.load(InheritedHistory())
    provider = Scripted(model="claude-haiku-4-5", replies=[answering("Checking.")])
    agent = Agent(provider=provider)

    await agent.run("Go on.", history=earlier("claude-haiku-4-5-20251001"), kernel=kernel)

    assert provider.prompts[0].messages[0].role is Role.USER
