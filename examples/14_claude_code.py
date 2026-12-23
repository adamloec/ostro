"""Claude Code: it fixes a failing test on your Claude plan, and asks before it changes anything.

    uv run --extra claude-code examples/14_claude_code.py

``ClaudeCode`` is a provider: the agent takes tools and an output type, and a kernel's plugins hold
for it, as with any other. The replies and the built-in tools, such as ``Edit`` and ``Bash``, are
Claude Code's. This one makes a small project with a failing test in a temporary folder.
``Approvals`` lets it read freely, and asks you about each edit and command.

It needs Claude Code installed, and its adapter:

    npm install -g @agentclientprotocol/claude-agent-acp@0.119.2

It runs on the Claude plan you are signed in to. To bill an API key instead, give it
``account=ClaudeCodeAccount(api_key=...)``.
"""

import asyncio
import tempfile
from pathlib import Path

from ostro import Agent, Kernel, RunTool, Text, tool
from ostro.plugins.tools import ApprovalMode, Approvals
from ostro.providers import ClaudeCode, ClaudeCodeAccount


@tool(reads_only=True)
async def discount_policy() -> str:
    """Look up how the shop's discounts work."""
    return "A discount of 0.25 takes a quarter off the total."


async def review(event: RunTool) -> str | None:
    """Ask at the terminal whether a call may run, and return why not when it may not."""
    question = f"\n{event.call.name} {event.call.arguments}\nRun it? [y/N] "
    said = await asyncio.to_thread(input, question)
    return None if said.strip().lower() == "y" else "The user said no."


def project(root: Path) -> None:
    """Write a project whose test fails: the discount is applied the wrong way round."""
    (root / "prices.py").write_text(
        "def total(prices, discount):\n    return sum(prices) * discount\n",
    )
    (root / "test_prices.py").write_text(
        "from prices import total\n\nassert total([10, 30], 0.25) == 30\nprint('ok')\n",
    )


async def main() -> None:
    """Sign in if need be, let Claude Code fix the project, and show what it changed."""
    account = ClaudeCodeAccount()
    if not (await account.status()).signed_in:
        await account.sign_in()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        project(root)
        claude = ClaudeCode(account=account, root=root)
        agent = Agent(provider=claude, tools=[discount_policy])
        async with Kernel() as kernel:
            await kernel.load(Approvals(mode=ApprovalMode.ASK, review=review))
            run = agent.stream("python3 test_prices.py fails. Fix the bug.", kernel=kernel)
            async for part in run:
                if isinstance(part, Text):
                    print(part.text, end="", flush=True)
        print(f"\n\n{(root / 'prices.py').read_text()}")


if __name__ == "__main__":
    asyncio.run(main())
