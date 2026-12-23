"""The provider base: sending a request, and trying again when the API is busy or unreachable."""

import json
from collections.abc import Callable, Iterator

import httpx2
import pytest

from ostro import Usage
from ostro.lib.exceptions import ProviderError
from ostro.providers import Anthropic, ListedModel, OpenAI, OpenAIChat, Price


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
    assert not raised.value.retryable
    assert len(sent) == 1


async def test_the_last_failure_raises_once_the_retries_run_out(provider, sent):
    down = provider(*(httpx2.Response(503, text="down") for _ in range(3)), retries=2)

    with pytest.raises(ProviderError, match="anthropic answered 503: down") as raised:
        await read(down)

    assert raised.value.retryable
    assert len(sent) == 3


async def test_a_spent_quota_is_not_tried_again_though_its_status_is_a_rate_limit(sent):
    spent = {"error": {"message": "You exceeded your quota.", "code": "insufficient_quota"}}
    transport = httpx2.MockTransport(answers(sent, httpx2.Response(429, json=spent)))
    openai = OpenAI(model="gpt-5.4-nano", api_key="k", retry_seconds=0)
    openai.open(httpx2.AsyncClient(base_url=openai.base_url, transport=transport))

    with pytest.raises(ProviderError, match="answered 429") as raised:
        async with openai.send("/responses", {}, {}):
            pass

    assert not raised.value.retryable
    assert len(sent) == 1


async def test_embeddings_come_back_in_the_order_of_their_texts(sent):
    rows = [{"index": 1, "embedding": [0.0, 1.0]}, {"index": 0, "embedding": [1.0, 0.0]}]
    reply = httpx2.Response(200, json={"data": rows, "usage": {"prompt_tokens": 4}})
    local = OpenAIChat(model="nomic-embed-text", base_url="http://localhost:1234/v1")
    transport = httpx2.MockTransport(answers(sent, reply))
    local.open(httpx2.AsyncClient(base_url=local.base_url, transport=transport))

    embedded = await local.embed(["first", "second"], dimensions=2)

    assert embedded.vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert embedded.usage == Usage(input_tokens=4)
    assert sent[0].url.path == "/v1/embeddings" and "authorization" not in sent[0].headers
    body = json.loads(sent[0].content)
    assert body == {
        "model": "nomic-embed-text", "input": ["first", "second"], "encoding_format": "float",
        "dimensions": 2,
    }


async def test_a_provider_that_does_not_list_embedding_refuses_to_embed():
    with pytest.raises(ProviderError, match="does not embed") as raised:
        await Anthropic(model="claude-haiku-5-5", api_key="k").embed(["hi"])

    assert not raised.value.retryable


def test_a_price_charges_each_kind_of_token_at_its_rate():
    price = Price(input=3, output=15, cache_read=0.3, cache_write=3.75)
    usage = Usage(
        input_tokens=1_000, output_tokens=2_000, cache_read_tokens=10_000, cache_write_tokens=4_000,
    )

    assert price.cost(usage) == pytest.approx(0.051)


def test_cache_tokens_without_a_rate_of_their_own_are_charged_as_input():
    price = Price(input=2, output=10)

    assert price.cost(Usage(cache_read_tokens=500_000, cache_write_tokens=500_000)) == 2


def test_a_long_prompt_is_charged_at_the_long_price():
    price = Price(input=1, output=1, long_from_tokens=100, long=Price(input=2, output=2))

    assert price.cost(Usage(input_tokens=60, cache_read_tokens=39)) == pytest.approx(99e-6)
    assert price.cost(Usage(input_tokens=60, cache_read_tokens=40)) == pytest.approx(200e-6)


def test_a_provider_takes_its_models_listed_price_and_window_unless_given_them():
    given = Price(input=1, output=2)

    listed = Anthropic(model="claude-opus-5-5", api_key="k")
    chosen = Anthropic(model="claude-opus-5-5", api_key="k", price=given, context_window=200_000)
    local = OpenAIChat(model="llama3", base_url="http://localhost:11434/v1")

    assert listed.price == Anthropic.models["claude-opus-5-5"].price
    assert listed.context_window == 1_000_000
    assert (chosen.price, chosen.context_window) == (given, 200_000)
    assert (local.price, local.context_window) == (None, None)
    assert OpenAI.models["gpt-5.4-nano"].context_window


def test_a_provider_charges_usage_only_when_it_has_a_price():
    priced = Anthropic(model="mine", api_key="k", price=Price(input=1, output=2))
    unpriced = Anthropic(model="mine", api_key="k")
    usage = Usage(output_tokens=1_000_000)

    assert priced.charge(usage) == Usage(output_tokens=1_000_000, cost_usd=2)
    assert unpriced.charge(usage) is usage
    assert priced.charge(None) is None


async def test_providers_share_one_client_per_address_unless_given_their_own():
    first = Anthropic(model="claude-opus-5-5", api_key="k")
    second = Anthropic(model="claude-haiku-5-5", api_key="k")
    other = Anthropic(model="claude-opus-5-5", api_key="k", base_url="http://proxy.test")
    own = Anthropic(model="claude-opus-5-5", api_key="k")

    async with httpx2.AsyncClient() as client:
        own.open(client)

        assert first.client is second.client
        assert other.client is not first.client
        assert own.client is client


@pytest.mark.parametrize(
    ("kind", "path", "header", "row", "name"),
    [
        (Anthropic, "/v1/models", "x-api-key", {"display_name": "Claude Opus 5.5"},
         "Claude Opus 5.5"),
        (OpenAI, "/v1/models", "authorization", {}, "m"),
        (OpenAIChat, "/v1/models", "authorization", {}, "m"),
    ],
)
async def test_an_api_lists_its_models(sent, kind, path, header, row, name):
    reply = httpx2.Response(200, json={"data": [{"id": "m", **row}]})
    provider = kind(model="any", api_key="k", base_url=(
        "https://api.test" if kind is Anthropic else "https://api.test/v1"
    ))
    transport = httpx2.MockTransport(answers(sent, reply))
    provider.open(httpx2.AsyncClient(base_url=provider.base_url, transport=transport))

    assert await provider.list_models() == [ListedModel(id="m", name=name)]
    assert (sent[0].method, sent[0].url.path) == ("GET", path) and "k" in sent[0].headers[header]
