"""Approvals — what may run, set by a mode that can change at any moment."""

from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import ClassVar

from pydantic import BaseModel, Field

from ostro.kernel import BasePlugin, Context
from ostro.messages import Text, ToolResult
from ostro.tools import RunTool


class ApprovalMode(StrEnum):
    """What a call to a tool that changes things needs before it runs.

    A call to a tool that only reads runs in every mode.
    """

    READ = "read"
    """Nothing: it is refused, and only tools that read run."""

    ASK = "ask"
    """The review's approval."""

    AUTO = "auto"
    """Nothing: every call runs."""


class ApprovalsConfig(BaseModel):
    """The mode approvals start in, and what reviews a call in ask mode."""

    mode: ApprovalMode = Field(
        default=ApprovalMode.ASK,
        description="The mode the plugin starts in. Set the plugin's mode to change it later.",
    )
    review: Callable[[RunTool], Awaitable[str | None]] | None = Field(
        default=None,
        description="Called in ask mode with each call of a tool that does not only read. It "
        "returns None to let the call run, or why it may not, which the model reads as the "
        "call's result. It may take as long as a person takes to answer. With none, ask mode "
        "refuses such calls, as read mode does.",
    )


class Approvals(BasePlugin[ApprovalsConfig]):
    """Lets each tool call of a kernel's runs run only as the mode allows.

    ``mode`` starts as the config says and can be set at any moment: the next call uses it,
    even in the middle of a run. Tools stay listed in every mode, so the prompt never changes
    and stays cached; the model learns of a refusal from the refused call's result. A call to a
    tool nobody offers goes on, and fails on its own.

    Attributes:
        refused: What the model reads when changes are off.
    """

    refused: ClassVar[str] = "Changes are off for now: only tools that read may run."

    async def apply(self, ctx: Context, config: ApprovalsConfig) -> None:
        """Start in the config's mode, in front of every tool call."""
        self.mode = config.mode
        ctx.on(RunTool, self.approve)

    async def approve(
        self, event: RunTool, proceed: Callable[[RunTool], Awaitable[ToolResult]],
    ) -> ToolResult:
        """Run the call when the mode allows it, or answer it with why not."""
        if self.mode is ApprovalMode.AUTO or event.tool is None or event.tool.reads_only:
            return await proceed(event)
        review = self.config.review
        if self.mode is ApprovalMode.ASK and review is not None:
            refusal = await review(event)
        else:
            refusal = self.refused
        if refusal is None:
            return await proceed(event)
        return ToolResult(call_id=event.call.id, content=[Text(text=refusal)], is_error=True)
