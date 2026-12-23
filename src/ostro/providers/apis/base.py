"""Model APIs — what every provider that asks one over HTTP shares."""

import asyncio
import json
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from typing import Any, ClassVar
from weakref import WeakKeyDictionary

import httpx2
from pydantic import BaseModel, Field, PrivateAttr

from ostro.core.messages import Usage
from ostro.core.provider import BaseProvider, Capability, ListedModel
from ostro.lib.exceptions import ProviderError


class Embeddings(BaseModel):
    """The vectors an embedding model made, one for each text, and what they used."""

    vectors: list[list[float]] = Field(description="One vector for each text, in their order.")
    usage: Usage | None = Field(
        default=None, description="The tokens read, and their cost when the price is known.",
    )


class BaseAPI(BaseProvider):
    """Base for a model API's provider: its key, its address, and how it sends a request.

    ``open`` gives it the HTTP client it sends with. One never opened sends with the client every
    provider for the same address shares on the event loop, so a provider made for each run opens
    no connection of its own, and the connections stay open for the next run.

    Attributes:
        retryable: The statuses worth another try: a timeout, a rate limit, an overloaded or
            failing server.
        exhausted: Error codes that, in the body of a ``retryable`` status, mean another try
            cannot help, such as a quota that is spent.
        listing: Where it lists its models.
        clients: The shared HTTP clients, by event loop, then by address and timeout. A loop's
            go when the loop does.
    """

    retryable: ClassVar[frozenset[int]] = frozenset({408, 429, 500, 502, 503, 504, 529})
    exhausted: ClassVar[frozenset[str]] = frozenset()
    listing: ClassVar[str] = "/models"
    clients: ClassVar[
        WeakKeyDictionary[asyncio.AbstractEventLoop, dict[tuple[str, float], httpx2.AsyncClient]]
    ] = WeakKeyDictionary()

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
    _client: httpx2.AsyncClient | None = PrivateAttr(default=None)

    @property
    def address(self) -> str:
        """Where the API is: its ``base_url``."""
        return self.base_url

    @property
    def keyed(self) -> dict[str, str]:
        """The headers that carry the key, when there is one."""
        return {"authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    @property
    def client(self) -> httpx2.AsyncClient:
        """The HTTP client it sends with: the one ``open`` gave it, or the shared one."""
        if self._client is not None:
            return self._client
        shared = BaseAPI.clients.setdefault(asyncio.get_running_loop(), {})
        key = (self.address, self.timeout_seconds)
        if key not in shared:
            shared[key] = self.connect()
        return shared[key]

    def connect(self) -> httpx2.AsyncClient:
        """Return a new HTTP client for the address, to be shared."""
        return httpx2.AsyncClient(base_url=self.base_url, timeout=self.timeout_seconds)

    def open(self, client: httpx2.AsyncClient) -> None:
        """Give the provider its own HTTP client in place of the shared one, for you to close."""
        self._client = client

    @asynccontextmanager
    async def send(
        self, path: str, body: dict[str, Any] | None, headers: dict[str, str],
    ) -> AsyncGenerator[httpx2.Response]:
        """POST ``body`` to ``path``, or GET it with None, and hold the reply open to read.

        A request that could not reach the API, or that the API answered with a ``retryable``
        status, is tried again up to ``retries`` times. A reply that has started streaming is not.

        Raises:
            ProviderError: The API answered with another error status, or with an ``exhausted``
                code, which is not ``retryable``; or every try failed.
        """
        request = self.client.build_request(
            "GET" if body is None else "POST", path, json=body, headers=headers,
        )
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

    async def list_models(self) -> list[ListedModel]:
        """Return the models the API lists for the key, in the API's order.

        An API may list models of other kinds too, such as those that embed text.

        Raises:
            ProviderError: The API could not be reached, or refused.
        """
        async with self.send(self.listing, None, self.keyed) as response:
            listed = json.loads(await response.aread())["data"]
        return [
            ListedModel(id=row["id"], name=row.get("display_name") or row["id"]) for row in listed
        ]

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
        async with self.send("/embeddings", body, self.keyed) as response:
            reply = json.loads(await response.aread())
        rows = sorted(reply["data"], key=lambda row: row["index"])
        used = reply.get("usage")
        usage = Usage(input_tokens=used["prompt_tokens"]) if used else None
        return Embeddings(vectors=[row["embedding"] for row in rows], usage=self.charge(usage))
