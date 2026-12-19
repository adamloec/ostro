"""The durability base: a run takes each reply and tool call from the kernel's durability."""

from typing import ClassVar

from ostro import Agent, tool
from ostro.agent import StreamReply
from ostro.kernel import Context, NoConfig
from ostro.messages import Message, Role, Text, ToolCall, ToolResult
from ostro.plugins.durability import BaseDurability
from ostro.plugins.tools import Approvals, ApprovalsConfig
from ostro.tools import RunTool
from tests.scripted import Scripted, answering, calling


class Local(BaseDurability[NoConfig]):
    """Runs each step here at once, and notes it: durability without an engine."""

    provides: ClassVar[tuple[type, ...]] = (BaseDurability,)

    async def apply(self, ctx: Context, config: NoConfig) -> None:
        await super().apply(ctx, config)
        self.steps: list[str] = []

    async def reply(self, event: StreamReply) -> Message:
        self.steps.append("reply")
        message = Message(role=Role.ASSISTANT)
        async for chunk in await StreamReply.open(event):
            message.absorb(chunk)
        return message

    async def execute(self, event: RunTool) -> ToolResult:
        self.steps.append(event.call.name)
        return await RunTool.execute(event)


@tool
async def city_id(name: str) -> str:
    """Find a city's id."""
    return "city_042"


@tool
async def delete(path: str) -> str:
    """Delete a file."""
    return f"Deleted {path}."


async def no_deleting(event: RunTool) -> str | None:
    return "Deleting is not allowed." if event.call.name == "delete" else None


async def test_a_durable_run_takes_its_steps_inside_the_wrappers_loaded_before(kernel):
    await kernel.load(Approvals, ApprovalsConfig(review=no_deleting))
    local = await kernel.load(Local)
    looking = ToolCall(id="1", name="city_id", arguments='{"name": "Paris"}')
    deleting = ToolCall(id="2", name="delete", arguments='{"path": "a.txt"}')
    provider = Scripted(replies=[calling(looking, deleting), answering("Paris is city_042.")])
    agent = Agent(provider=provider, tools=[city_id, delete])

    run = agent.stream("Find Paris.", kernel=kernel)
    pieces = [piece async for piece in run]

    assert local.steps == ["reply", "city_id", "reply"]
    found, refused = run.added[2].parts
    assert found == ToolResult(call_id="1", content=[Text(text="city_042")])
    assert isinstance(refused, ToolResult) and refused.is_error
    assert pieces[-1] == Text(text="Paris is city_042.")
    assert run.text == "Paris is city_042."
