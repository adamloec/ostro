"""Tools: a function a model can call, with the pydantic model its arguments validate against."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from ostro.messages import File, Text, ToolCall, ToolResult
from ostro.providers import ToolSpec


@dataclass(frozen=True)
class Tool:
    """A function a model can call.

    Attributes:
        name: The name the model calls it by.
        description: What it does, for the model.
        parameters: The pydantic model its arguments validate against.
        function: Called with the validated arguments; returns text, or text and file parts.
    """

    name: str
    description: str
    parameters: type[BaseModel]
    function: Callable[[Any], Awaitable[str | list[Text | File]]]

    def spec(self) -> ToolSpec:
        """Return the tool as a model sees it."""
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=self.parameters.model_json_schema(),
        )

    async def run(self, call: ToolCall) -> ToolResult:
        """Run the tool for one call.

        Arguments that do not validate, and an exception the function raises, come back as an
        error result the model can read, rather than raising.
        """
        try:
            arguments = self.parameters.model_validate_json(call.arguments or "{}")
        except ValidationError as error:
            failure = Text(text=f"The arguments are invalid: {error}")
            return ToolResult(call_id=call.id, content=[failure], is_error=True)
        try:
            output = await self.function(arguments)
        except Exception as error:
            failure = Text(text=f"{type(error).__name__}: {error}")
            return ToolResult(call_id=call.id, content=[failure], is_error=True)
        content: list[Text | File] = [Text(text=output)] if isinstance(output, str) else output
        return ToolResult(call_id=call.id, content=content)
