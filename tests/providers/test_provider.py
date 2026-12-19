"""The provider base: sending a request, and trying again when the API is busy or unreachable."""

from collections.abc import Callable, Iterator

import httpx2
import pytest

from ostro.lib.exceptions import ProviderError
from ostro.providers import Anthropic


def answers(
    sent: list[httpx2.Request], *replies: httpx2.Response | Exception,
) -> Callable[[httpx2.Request], httpx2.Response]:
    """Return a transport handler that logs each request in ``sent`` and gives ``replies`` in
    turn, raising the exceptions among them."""
    queue: Iterator[httpx2.Response | Exception] = iter(replies)

    def handle(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        reply = next(queue)
        if isinstance(reply, Exception):
            raise reply
        return reply

    return handle


@pytest.fixture
def sent() -> list[httpx2.Request]:
    """Every request the API was sent, in order."""
    return []


@pytest.fixture
def provider(sent):
    """Return a function giving a provider whose API answers with ``replies`` in turn."""

    def make(*replies: httpx2.Response | Exception, retries: int = 2) -> Anthropic:
        transport = httpx2.MockTransport(answers(sent, *replies))
        made = Anthropic(model="claude-opus-5-5", api_key="k", retries=retries, retry_seconds=0)
        made.open(httpx2.AsyncClient(base_url=made.base_url, transport=transport))
        return made

    return make


async def read(provider: Anthropic) -> str:
    async with provider.send("/v1/messages", {}, {}) as response:
        return (await response.aread()).decode()


async def test_a_busy_api_is_tried_again_until_it_answers(provider, sent):
    busy = provider(
        httpx2.Response(529, json={"error": {"message": "overloaded"}}),
        httpx2.Response(429, headers={"retry-after": "0"}, text="slow down"),
        httpx2.Response(200, text="ok"),
    )

    assert await read(busy) == "ok"
    assert len(sent) == 3


async def test_an_unreachable_api_is_tried_again(provider, sent):
    flaky = provider(httpx2.ConnectError("refused"), httpx2.Response(200, text="ok"))

    assert await read(flaky) == "ok"
    assert len(sent) == 2


async def test_a_refused_request_is_not_tried_again(provider, sent):
    refusing = provider(httpx2.Response(400, json={"error": {"message": "bad request"}}))

    with pytest.raises(ProviderError, match="anthropic answered 400") as raised:
        await read(refusing)

    assert raised.value.context["status"] == 400
    assert len(sent) == 1


async def test_the_last_failure_raises_once_the_retries_run_out(provider, sent):
    down = provider(*(httpx2.Response(503, text="down") for _ in range(3)), retries=2)

    with pytest.raises(ProviderError, match="anthropic answered 503: down"):
        await read(down)

    assert len(sent) == 3
