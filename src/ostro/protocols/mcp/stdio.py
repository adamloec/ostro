"""An MCP server run as a program, spoken to over its standard input and output."""

import asyncio
import json
import os
from contextlib import suppress
from typing import Any

from pydantic import Field, PrivateAttr

from ostro.lib.exceptions import MCPError
from ostro.protocols.mcp.server import BaseMCPServer


class StdioServer(BaseMCPServer):
    """An MCP server run as a child process, spoken to on its standard input and output.

    Its standard error passes through, so its logs show where this process's do.
    """

    command: list[str] = Field(description="The program and its arguments.")
    env: dict[str, str] = Field(
        default_factory=dict,
        repr=False,
        exclude=True,
        description="Variables added to this process's environment for the server, such as "
        "its API key. They never show in repr or a dump.",
    )
    _process: asyncio.subprocess.Process | None = PrivateAttr(default=None)
    _reader: asyncio.Task[None] | None = PrivateAttr(default=None)
    _waiting: dict[int, asyncio.Future[dict[str, Any]]] = PrivateAttr(default_factory=dict)

    async def connect(self) -> None:
        """Start the server, and the task that reads what it sends."""
        self._process = await asyncio.create_subprocess_exec(
            *self.command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            env={**os.environ, **self.env},
            limit=2**24,
        )
        self._reader = asyncio.create_task(self.read())

    async def close(self) -> None:
        """Close the server's input, and stop it if it has not ended within two seconds."""
        if self._process is not None and self._process.returncode is None:
            if self._process.stdin is not None:
                self._process.stdin.close()
            try:
                await asyncio.wait_for(self._process.wait(), 2)
            except TimeoutError:
                self._process.kill()
                await self._process.wait()
        if self._reader is not None:
            self._reader.cancel()
            with suppress(asyncio.CancelledError):
                await self._reader

    async def read(self) -> None:
        """Give each response to the request waiting for it, until the server's output ends.

        A request from the server is answered: a ping with an empty result, anything else with
        method not found. Notifications are ignored.
        """
        assert self._process is not None and self._process.stdout is not None
        async for line in self._process.stdout:
            with suppress(ValueError):
                message = json.loads(line)
                if "method" not in message:
                    waiting = self._waiting.get(message.get("id"))
                    if waiting is not None and not waiting.done():
                        waiting.set_result(message)
                elif "id" in message:
                    known = message["method"] == "ping"
                    unknown = {"code": -32601, "message": "Method not found"}
                    answer = {"result": {}} if known else {"error": unknown}
                    await self.write({"jsonrpc": "2.0", "id": message["id"], **answer})
        for waiting in self._waiting.values():
            if not waiting.done():
                waiting.set_exception(MCPError("The server's output ended"))

    async def write(self, message: dict[str, Any]) -> None:
        """Send one message as a line on the server's input."""
        assert self._process is not None and self._process.stdin is not None
        self._process.stdin.write(json.dumps(message).encode() + b"\n")
        await self._process.stdin.drain()

    async def exchange(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Send ``message`` and wait for the response with its id, up to ``timeout_seconds``."""
        if "id" not in message:
            await self.write(message)
            return None
        waiting = asyncio.get_running_loop().create_future()
        self._waiting[message["id"]] = waiting
        try:
            await self.write(message)
            async with asyncio.timeout(self.timeout_seconds):
                return await waiting
        finally:
            self._waiting.pop(message["id"], None)
