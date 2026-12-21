"""Providers — the base every model API adapter extends."""

import asyncio
import json
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from enum import StrEnum
from importlib.resources import files
from typing import Any, ClassVar, Self
from weakref import WeakKeyDictionary

import httpx2
from pydantic import BaseModel, Field, PrivateAttr, TypeAdapter, model_validator

from ostro.lib.exceptions import ProviderError
from ostro.messages import Chunk, Usage
from ostro.providers.prompt import Prompt


class Capability(StrEnum):
    """Something a provider's API does natively, beyond streaming text and calling tools.

    A provider lists its own in ``capabilities``, as they hold with the reference model its
    docstring names. A setting for one it lacks is left out of the request, and Ostro's own
    fallback, where it has one, does the work.
    """

    STRUCTURED_OUTPUT = "structured_output"
    """The answer is held to the output schema. Without it, Ostro validates and asks again."""
    EFFORT = "effort"
    """It takes an effort, with or without tools."""
    READABLE_THINKING = "readable_thinking"
    """It shows its thinking, or a summary of it, when asked."""
    SAMPLING = "sampling"
    """It takes a temperature and top_p."""
    STOP_SEQUENCES = "stop_sequences"
    """It ends a reply at a stop sequence."""
    PROMPT_CACHE = "prompt_cache"
    """A prompt's repeated start is read from a cache, at a lower price, once caching is on."""
    COMPACTION = "compaction"
    """It compacts a long conversation itself, past a threshold, and the reply carries it."""
    EMBEDDING = "embedding"
    """It turns text into vectors, with an embedding model, through ``embed``."""


class Price(BaseModel):
    """What a model costs, in US dollars per million tokens.

    A model that charges more for a long prompt has ``long``: the price of a prompt of
    ``long_from_tokens`` or more, cache reads and writes included.
    """

    input: float = Field(description="Per million prompt tokens read at the full rate.")
    output: float = Field(description="Per million tokens written, thinking included.")
    cache_read: float | None = Field(
        default=None,
        description="Per million prompt tokens read from the cache. None charges them as input.",
    )
    cache_write: float | None = Field(
        default=None,
        description="Per million prompt tokens written to the cache. None charges them as input.",
    )
    long_from_tokens: int | None = Field(
        default=None, description="The prompt size from which ``long`` applies.",
    )
    long: Price | None = Field(default=None, description="The price of a long prompt.")

    def cost(self, usage: Usage) -> float:
        """Return what ``usage`` costs, in US dollars."""
        prompt = usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens
        if self.long is not None and prompt >= (self.long_from_tokens or 0):
            return self.long.cost(usage)
        read = self.input if self.cache_read is None else self.cache_read
        write = self.input if self.cache_write is None else self.cache_write
        spent = (
            usage.input_tokens * self.input
            + usage.output_tokens * self.output
            + usage.cache_read_tokens * read
            + usage.cache_write_tokens * write
        )
        return spent / 1_000_000


class ModelInfo(BaseModel):
    """What the model table lists for one model: its price and its context window."""

    price: Price | None = Field(default=None, description="What the model costs.")
    context_window: int | None = Field(
        default=None, description="The most tokens the model reads, prompt and reply together.",
    )

    @staticmethod
    def table(provider: str) -> dict[str, ModelInfo]:
        """Return what ``models.json`` lists for each of ``provider``'s models, by id.

        ``scripts/model_lists.py`` writes the file from OpenRouter's list of models.
        """
        listed = files("ostro.providers").joinpath("models.json").read_text()
        return TypeAdapter(dict[str, dict[str, ModelInfo]]).validate_json(listed).get(provider, {})


class Embeddings(BaseModel):
    """The vectors an embedding model made, one for each text, and what they used."""

    vectors: list[list[float]] = Field(description="One vector for each text, in their order.")
    usage: Usage | None = Field(
        default=None, description="The tokens read, and their cost when the price is known.",
    )


class BaseProvider(BaseModel, ABC):
    """Base for a model provider: the model it asks for, its key, and how it talks to its API.

    A provider is configured like any pydantic model, and an agent is given one. ``open`` gives
    it the HTTP client it sends with. One never opened sends with the client every provider for
    the same address shares on the event loop, so a provider made for each run opens no
    connection of its own, and the connections stay open for the next run.
    It translates a ``Prompt`` into its API's request and the streamed reply into ``Chunk``
    objects, which ``Message.absorb`` folds.

    Attributes:
        retryable: The statuses worth another try: a timeout, a rate limit, an overloaded or
            failing server.
        exhausted: Error codes that, in the body of a ``retryable`` status, mean another try
            cannot help, such as a quota that is spent.
        clients: The shared HTTP clients, by event loop, then by address and timeout. A loop's
            go when the loop does.
        capabilities: What its API does natively. None here; each provider names its own.
        compaction_floor: The smallest threshold, in tokens, its native compaction takes. Below
            it, the agent compacts the conversation itself.
        models: What the model table lists for each model the provider knows, by id: none
            here, and each provider's from ``ModelInfo.table``.
    """

    retryable: ClassVar[frozenset[int]] = frozenset({408, 429, 500, 502, 503, 504, 529})
    exhausted: ClassVar[frozenset[str]] = frozenset()
    models: ClassVar[dict[str, ModelInfo]] = {}
    capabilities: ClassVar[frozenset[Capability]] = frozenset()
    compaction_floor: ClassVar[int] = 0
    clients: ClassVar[
        WeakKeyDictionary[asyncio.AbstractEventLoop, dict[tuple[str, float], httpx2.AsyncClient]]
    ] = WeakKeyDictionary()

    name: str = Field(description="The provider's name, as its errors report it.")
    model: str = Field(description="The model it asks for, by the provider's own id.")
    api_key: str = Field(
        default="",
        repr=False,
        exclude=True,
        description="The API key, sent when set. It never shows in repr or a dump.",
    )
    base_url: str = Field(description="The API's address.")
    timeout_seconds: float = Field(default=600, description="How long one request may take.")
    retries: int = Field(
        default=2, description="How many times a failed request is tried again before it fails.",
    )
    retry_seconds: float = Field(
        default=1,
        description="The first wait before trying again, doubling with each try, unless the API "
        "says how long to wait with retry-after.",
    )
    price: Price | None = Field(
        default=None,
        description="What the model costs, for a model the provider's models do not list or a "
        "rate of your own. Left unset, it is the listed price, or None for an unlisted model.",
    )
    context_window: int | None = Field(
        default=None,
        description="The most tokens the model reads, prompt and reply together, for a model the "
        "provider's models do not list. Left unset, it is the listed window, or None for an "
        "unlisted model.",
    )
    _client: httpx2.AsyncClient | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def listed(self) -> Self:
        """Take the model's price and window from ``models`` where none was given."""
        info = self.models.get(self.model, ModelInfo())
        self.price = self.price or info.price
        self.context_window = self.context_window or info.context_window
        return self

    def charge(self, usage: Usage | None) -> Usage | None:
        """Return ``usage`` with what it cost, when the model's price is known."""
        if usage is None or self.price is None:
            return usage
        return usage.model_copy(update={"cost_usd": self.price.cost(usage)})

    @property
    def client(self) -> httpx2.AsyncClient:
        """The HTTP client it sends with: the one ``open`` gave it, or the shared one."""
        if self._client is not None:
            return self._client
        shared = BaseProvider.clients.setdefault(asyncio.get_running_loop(), {})
        key = (self.base_url, self.timeout_seconds)
        if key not in shared:
            shared[key] = httpx2.AsyncClient(base_url=self.base_url, timeout=self.timeout_seconds)
        return shared[key]

    def open(self, client: httpx2.AsyncClient) -> None:
        """Give the provider its own HTTP client in place of the shared one, for you to close."""
        self._client = client

    @asynccontextmanager
    async def send(
        self, path: str, body: dict[str, Any], headers: dict[str, str],
    ) -> AsyncGenerator[httpx2.Response]:
        """POST ``body`` to ``path``, and hold the streamed reply open while the caller reads it.

        A request that could not reach the API, or that the API answered with a ``retryable``
        status, is tried again up to ``retries`` times. A reply that has started streaming is not.

        Raises:
            ProviderError: The API answered with another error status, or with an ``exhausted``
                code, which is not ``retryable``; or every try failed.
        """
        request = self.client.build_request("POST", path, json=body, headers=headers)
        for attempt in range(self.retries + 1):
            wait = self.retry_seconds * 2**attempt
            try:
                response = await self.client.send(request, stream=True)
            except httpx2.TransportError as error:
                failure = ProviderError(
                    f"{self.name} could not be reached: {error!r}", context={"provider": self.name},
                )
            else:
                if response.status_code == 200:
                    try:
                        yield response
                    finally:
                        await response.aclose()
                    return
                await response.aread()
                await response.aclose()
                spent = any(code in response.text for code in self.exhausted)
                retryable = response.status_code in self.retryable and not spent
                failure = ProviderError(
                    f"{self.name} answered {response.status_code}: {response.text}",
                    context={"provider": self.name, "status": response.status_code},
                    retryable=retryable,
                )
                if not retryable:
                    raise failure
                asked = response.headers.get("retry-after", "")
                wait = float(asked) if asked.replace(".", "", 1).isdigit() else wait
            if attempt == self.retries:
                raise failure
            await asyncio.sleep(wait)

    async def embed(self, texts: Sequence[str], *, dimensions: int | None = None) -> Embeddings:
        """Return a vector for each of ``texts``, in order, from the provider's embedding model.

        It posts to ``/embeddings`` in the shape OpenAI's API, and the servers compatible with
        it, take. A provider that does not list ``Capability.EMBEDDING`` refuses.

        Args:
            texts: What to embed, each into a vector of its own.
            dimensions: How many numbers each vector holds, for a model that can shorten them.
                None keeps the model's own size.

        Raises:
            ProviderError: The provider does not embed text, or refused the request.
        """
        if Capability.EMBEDDING not in self.capabilities:
            raise ProviderError(
                f"{self.name} does not embed text",
                context={"provider": self.name},
                retryable=False,
            )
        body: dict[str, Any] = {
            "model": self.model, "input": list(texts), "encoding_format": "float",
        }
        if dimensions is not None:
            body["dimensions"] = dimensions
        headers = {"authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        async with self.send("/embeddings", body, headers) as response:
            reply = json.loads(await response.aread())
        rows = sorted(reply["data"], key=lambda row: row["index"])
        used = reply.get("usage")
        usage = Usage(input_tokens=used["prompt_tokens"]) if used else None
        return Embeddings(vectors=[row["embedding"] for row in rows], usage=self.charge(usage))

    @abstractmethod
    def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Send ``prompt`` and yield the reply as it streams.

        Raises:
            ProviderError: The provider refused the request or broke off the reply.
        """
