"""Programs — the base of what powers an agent with a loop of its own, such as Claude Code."""

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator

from ostro.core.messages import Chunk, ToolResult
from ostro.core.prompt import Prompt
from ostro.core.tools import Tool


class BaseProgram(ABC):
    """One run's program, held to the run's loop: it waits wherever the run has a say.

    The run and the program pass each other nothing but messages, so they can be on different
    machines, as they are in a durable run. A program starts at the first reply it is asked for,
    and goes on from the conversation in the prompt, whatever became of the one before it.

    When it makes a call outside its reply, as a subagent does, it calls the ``perform`` it was
    made with, and the run takes the call through its plugins like any other.
    """

    @abstractmethod
    def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Yield the program's next reply, and leave it waiting at its tool calls."""

    @abstractmethod
    def tool(self, name: str) -> Tool | None:
        """Return the program's own tool ``name``, which runs in it, or None when it has none."""

    @abstractmethod
    async def settle(self, result: ToolResult) -> None:
        """Take the final result of a call, its own tool's or one of the run's, for its model."""

    @abstractmethod
    async def close(self) -> None:
        """Stop the program where it is."""
