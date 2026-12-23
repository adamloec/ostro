"""An agent of Ostro's served over ACP, for the server's tests. What a prompt says picks its reply.

    python served.py SESSIONS_FOLDER
"""

import asyncio
import sys
from pathlib import Path

from ostro import Agent, Message, Role, StopReason, Text, Thinking, ToolCall, Usage, tool
from ostro.lib.exceptions import ProviderError
from ostro.plugins.tools import Approvals
from ostro.protocols.acp import ACPServer, ACPSession
from ostro.providers import Price, Prompt
from ostro.storage import FileStore
from ostro.testing import Scripted, answering, calling


@tool
async def write(text: str) -> str:
    """Write it down."""
    return f"Wrote {text}."


@tool(reads_only=True)
async def wait() -> str:
    """Wait for good."""
    await asyncio.Event().wait()
    return ""


def reply(prompt: Prompt) -> Message:
    """Return the reply the conversation's latest message calls for."""
    latest = prompt.messages[-1]
    used = Usage(input_tokens=90, output_tokens=10)
    if latest.role is Role.USER and not latest.text:
        said = latest.parts[0].content[0].text if hasattr(latest.parts[0], "content") else "file"
        return answering(said, used)
    match latest.text.split():
        case ["write", text]:
            at = len(prompt.messages)
            arguments = f'{{"text": "{text}"}}'
            return calling(ToolCall(id=f"w{at}", name="write", arguments=arguments))
        case ["wait"]:
            return calling(ToolCall(id="wait", name="wait"))
        case ["tools"]:
            return answering(" ".join(spec.name for spec in prompt.tools))
        case ["all"]:
            return answering(" | ".join(message.text for message in prompt.messages))
        case ["think"]:
            parts = [Thinking(text="Hm."), Text(text="So.")]
            return Message(role=Role.ASSISTANT, parts=parts, stop=StopReason.MAX_TOKENS)
        case ["break"]:
            raise ProviderError("The model is down", retryable=False)
    return answering(latest.text, used)


if __name__ == "__main__":
    provider = Scripted(reply=reply, context_window=1000, price=Price(input=1, output=1))
    store = FileStore(directory=Path(sys.argv[1])) if len(sys.argv) > 1 else None
    served = Agent(name="scribe", provider=provider, tools=[write, wait], store=store)
    asyncio.run(ACPServer(
        agent=lambda root: served.model_copy(update={"instructions": f"Work in {root}."}),
        plugins=lambda root: [Approvals(review=ACPSession.review)],
    ).serve())
