"""The errand run by Ostro's agents."""

from temporalio import workflow

with workflow.unsafe.imports_passed_through():
    from ostro import Agent, MemoryStore, tool
    from ostro.kernel import BasePlugin, Context, Kernel
    from ostro.messages import Message, Role, ToolCall, ToolResult
    from ostro.plugins.durability.temporal import Temporal
    from ostro.providers import Prompt
    from ostro.testing import Scripted, answering, calling
    from ostro.tools import ListTools


def write(prompt: Prompt) -> Message:
    """Return the next reply to a request."""
    parts = [part for message in prompt.messages for part in message.parts]
    found = sum(isinstance(part, ToolResult) for part in parts)
    if found == int(next(message.text for message in prompt.messages if message.role is Role.USER)):
        return answering("Done.")
    return calling(ToolCall(id=str(found), name="look", arguments=f'{{"number": {found}}}'))


@tool
async def look(number: int) -> str:
    """Look a place up by its number."""
    return f"Place {number}: ".ljust(400, "x")


class Places(BasePlugin):
    """Offers the lookup, as a plugin a worker loads for each step."""

    async def apply(self, ctx: Context) -> None:
        """Offer the lookup to every run in the kernel."""
        ctx.on(ListTools, ListTools.offering(look))


agents = {
    "plain": Agent(name="plain", provider=Scripted(reply=write), tools=[look]),
    "session": Agent(
        name="session", provider=Scripted(reply=write), tools=[look], store=MemoryStore(),
    ),
    "plugin": Agent(name="plugin", provider=Scripted(reply=write)),
}
"""The agent with a tool of its own, the same keeping a session, and one with a plugin's tool."""


@workflow.defn
class ByOstro:
    """Runs the errand with one of the agents."""

    @workflow.run
    async def run(self, prompt: str, name: str) -> str:
        """Return the answer."""
        agent = agents[name]
        session = workflow.info().workflow_id if agent.store else None
        async with Kernel() as kernel:
            await kernel.load(Temporal())
            run = await agent.run(prompt, session=session, kernel=kernel)
        return run.text
