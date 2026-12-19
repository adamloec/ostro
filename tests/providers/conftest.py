"""Recorded HTTP: each provider test replays a real exchange saved under ``cassettes/``.

With ``OSTRO_RECORD=1`` and the provider's API key in the environment, the client calls the real
API and saves the exchange again. A replay checks that the request body equals the recorded one,
so a change in how a prompt is translated fails the test until it is recorded again. Saved
exchanges hold the request body and the streamed reply, never headers or keys.
"""

import json
import os
from functools import partial
from pathlib import Path

import httpx2
import pytest

from ostro.messages import Message, Role
from ostro.providers import BaseProvider, Prompt


def replay(cassette: dict, request: httpx2.Request) -> httpx2.Response:
    """Answer ``request`` with the recorded reply, after checking it is the recorded request."""
    assert json.loads(request.content) == cassette["request"]
    return httpx2.Response(
        cassette["status"],
        content=cassette["body"].encode(),
        headers={"content-type": "text/event-stream"},
    )


async def save(path: Path, response: httpx2.Response) -> None:
    """Save a live exchange as a cassette, reading the whole reply first."""
    await response.aread()
    cassette = {
        "request": json.loads(response.request.content),
        "status": response.status_code,
        "body": response.text,
    }
    path.write_text(json.dumps(cassette, indent=2) + "\n")


@pytest.fixture
async def recorded():
    """Return a function giving an HTTP client that replays, or records, one named cassette."""
    clients: list[httpx2.AsyncClient] = []

    def client(name: str, base_url: str) -> httpx2.AsyncClient:
        path = Path(__file__).parent / "cassettes" / f"{name}.json"
        if os.environ.get("OSTRO_RECORD"):
            hooks = {"response": [partial(save, path)]}
            http = httpx2.AsyncClient(base_url=base_url, timeout=600, event_hooks=hooks)
        else:
            transport = httpx2.MockTransport(partial(replay, json.loads(path.read_text())))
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
