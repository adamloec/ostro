"""Approvals — what may run, set by a mode that can change at any moment."""

from collections.abc import Awaitable, Callable
from enum import StrEnum
from pathlib import Path
from typing import ClassVar

from pydantic import Field

from ostro.core.events import RunTool
from ostro.core.kernel import BasePlugin, Context
from ostro.core.messages import Text, ToolResult


class ApprovalMode(StrEnum):
    """What a call to a tool that changes things needs before it runs.

    A call to a tool that only reads runs in every mode.
    """

    READ = "read"
    """Nothing: it is refused, and only tools that read run."""

    ASK = "ask"
    """The review's approval."""

    EDIT = "edit"
    """Nothing when all it does is change a file under ``root`` that is not hidden. Any other
    needs the review's approval. A hidden file can hold commands, as a Git hook does."""

    AUTO = "auto"
    """Nothing: every call runs."""


class Approvals(BasePlugin):
    """Lets each tool call of a kernel's runs run only as the mode allows.

    ``mode`` can be set at any moment: the next call uses it, even in the middle of a run. Tools
    stay listed in every mode, so the prompt never changes and stays cached; the model learns of
    a refusal from the refused call's result. A call to a tool nobody offers goes on, and fails
    on its own. ``allow`` has it let calls like one run without the review from then on.

    Attributes:
        refused: What the model reads when changes are off.
    """

    refused: ClassVar[str] = "Changes are off for now: only tools that read may run."

    mode: ApprovalMode = Field(
        default=ApprovalMode.ASK, description="What a call that changes things needs to run.",
    )
    root: Path | None = Field(
        default=None,
        description="The folder whose files edit mode lets change, which paths are relative to. "
        "With none, edit mode is as ask mode.",
    )
    allowed: list[str] = Field(
        default_factory=list,
        description="The calls that run in ask and edit mode without the review, each as "
        "``rule`` names it, such as ``run(pytest -q)``.",
    )
    review: Callable[[RunTool], Awaitable[str | None]] | None = Field(
        default=None,
        description="Called in ask and edit mode with each call the mode does not let run. It "
        "returns None to let the call run, or why it may not, which the model reads as the "
        "call's result. It may take as long as a person takes to answer: in a durable run it "
        "runs in the workflow, where it can wait on a signal. With none, such calls are "
        "refused, as in read mode.",
    )

    async def apply(self, ctx: Context) -> None:
        """Stand in front of every tool call."""
        ctx.on(RunTool, self.approve)

    async def approve(
        self, event: RunTool, proceed: Callable[[RunTool], Awaitable[ToolResult]],
    ) -> ToolResult:
        """Run the call when the mode allows it, or answer it with why not."""
        if self.allows(event):
            return await proceed(event)
        if self.review is None or self.mode is ApprovalMode.READ:
            refusal: str | None = self.refused
        else:
            refusal = await self.review(event)
        if refusal is None:
            return await proceed(event)
        return ToolResult(call_id=event.call.id, content=[Text(text=refusal)], is_error=True)

    def allows(self, event: RunTool) -> bool:
        """Return whether the call may run with no review, as the mode is now."""
        tool = event.tool
        if tool is None or tool.reads_only or self.mode is ApprovalMode.AUTO:
            return True
        if self.mode is ApprovalMode.READ:
            return False
        if self.rule(event) in self.allowed:
            return True
        return self.mode is ApprovalMode.EDIT and tool.edits and self.holds(tool.target(event.call))

    def allow(self, event: RunTool) -> None:
        """Let calls like this one run without the review from now on: those with its ``rule``."""
        self.allowed = [*self.allowed, self.rule(event)]

    @staticmethod
    def rule(event: RunTool) -> str:
        """Return what calls like this one have in common: the tool, and what they act on."""
        tool, name = event.tool, event.call.name
        if tool is None or tool.acts_on is None:
            return name
        return f"{name}({tool.target(event.call)})"

    def holds(self, path: str) -> bool:
        """Return whether ``path`` leads to a file under ``root`` that is not hidden."""
        if self.root is None or not path:
            return False
        root = self.root.resolve()
        found = (root / path).resolve()
        return found.is_relative_to(root) and not any(
            part.startswith(".") for part in found.relative_to(root).parts
        )
