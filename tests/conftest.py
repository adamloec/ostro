"""Shared fixtures: a kernel, and recorded HTTP for anything that calls a model API.

A recorded test replays real exchanges saved in a ``cassettes/`` folder beside its test file,
one JSON list of exchanges per cassette, in the order they happened. With ``OSTRO_RECORD=1``
and the provider's API key in the environment, the client calls the real API instead and saves
the exchanges again. A replay checks each request body against the recorded one, so a change in
how a prompt is translated fails the test until it is recorded again. Saved exchanges hold the
request body and the streamed reply, never headers or keys.
"""

import json
import os
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import httpx2
import pytest

from ostro.kernel import Kernel
from ostro.messages import Message, Role
from ostro.providers import BaseProvider, Prompt


def replay(exchanges: Iterator[dict], request: httpx2.Request) -> httpx2.Response:
    """Answer ``request`` with the next recorded reply, after checking the request matches."""
    exchange = next(exchanges, None)
    assert exchange is not None, "The test sent more requests than the cassette recorded"
    assert json.loads(request.content) == exchange["request"]
    return httpx2.Response(
        exchange["status"],
        content=exchange["body"].encode(),
        headers={"content-type": "text/event-stream"},
    )


async def save(path: Path, exchanges: list[dict], response: httpx2.Response) -> None:
    """Add a live exchange to the cassette, reading the whole reply first."""
    await response.aread()
    exchanges.append(
        {
            "request": json.loads(response.request.content),
            "status": response.status_code,
            "body": response.text,
        },
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(exchanges, indent=2) + "\n")


@pytest.fixture
async def kernel():
    async with Kernel() as kernel:
        yield kernel


@pytest.fixture
async def recorded(request):
    """Return a function giving an HTTP client that replays, or records, one named cassette."""
    clients: list[httpx2.AsyncClient] = []

    def client(name: str, base_url: str) -> httpx2.AsyncClient:
        path = request.path.parent / "cassettes" / f"{name}.json"
        if os.environ.get("OSTRO_RECORD"):
            hooks = {"response": [partial(save, path, [])]}
            http = httpx2.AsyncClient(base_url=base_url, timeout=600, event_hooks=hooks)
        else:
            exchanges = iter(json.loads(path.read_text()))
            transport = httpx2.MockTransport(partial(replay, exchanges))
            http = httpx2.AsyncClient(base_url=base_url, transport=transport)
        clients.append(http)
        return http

    yield client
    for http in clients:
        await http.aclose()


@pytest.fixture
def fold():
    """Return a function that streams a prompt through a provider and folds the reply."""

    async def collect(provider: BaseProvider, prompt: Prompt) -> Message:
        message = Message(role=Role.ASSISTANT)
        async for chunk in provider.stream(prompt):
            message.absorb(chunk)
        return message

    return collect
