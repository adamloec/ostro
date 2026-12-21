"""Testing: the scripted provider plays back the replies it was given, or writes each one."""

from ostro import Agent
from ostro.testing import Scripted, answering


async def test_a_scripted_reply_can_be_written_from_the_request():
    provider = Scripted(reply=lambda prompt: answering(f"You said: {prompt.messages[-1].text}"))

    run = await Agent(provider=provider).run("hello")

    assert run.text == "You said: hello"
    assert len(provider.prompts) == 1
