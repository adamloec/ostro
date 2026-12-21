"""The errand run by pydantic-ai's agent."""

from temporalio import workflow

with workflow.unsafe.imports_passed_through():
    from pydantic_ai import Agent
    from pydantic_ai.durable_exec.temporal import PydanticAIWorkflow, TemporalDurability
    from pydantic_ai.messages import (
        ModelMessage,
        ModelResponse,
        TextPart,
        ToolCallPart,
        ToolReturnPart,
    )
    from pydantic_ai.models.function import AgentInfo, FunctionModel


def write(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Return the next reply to a request."""
    parts = [part for message in messages for part in message.parts]
    found = sum(isinstance(part, ToolReturnPart) for part in parts)
    if found == int(str(parts[0].content)):  # pyright: ignore[reportAttributeAccessIssue]
        return ModelResponse(parts=[TextPart("Done.")])
    call = ToolCallPart("look", {"number": found}, tool_call_id=str(found))
    return ModelResponse(parts=[call])


agent = Agent(FunctionModel(write), name="errand", capabilities=[TemporalDurability()])
"""The agent, whose model and tool calls Temporal keeps."""


@agent.tool_plain
async def look(number: int) -> str:
    """Look a place up by its number."""
    return f"Place {number}: ".ljust(400, "x")


@workflow.defn
class ByPydanticAI(PydanticAIWorkflow):
    """Runs the errand."""

    __pydantic_ai_agents__ = [agent]

    @workflow.run
    async def run(self, prompt: str) -> str:
        """Return the answer."""
        return (await agent.run(prompt)).output
