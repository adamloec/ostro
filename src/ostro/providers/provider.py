"""Providers — the base every model API adapter extends."""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any, ClassVar

import httpx2
from pydantic import BaseModel, Field, PrivateAttr

from ostro.lib.exceptions import ProviderError
from ostro.messages import Chunk
from ostro.providers.prompt import Prompt


class BaseProvider(BaseModel, ABC):
    """Base for a model provider: the model it asks for, its key, and how it talks to its API.

    A provider is configured like any pydantic model, and an agent is given one. ``open`` gives
    it the HTTP client it sends with; one never opened opens its own on first use and keeps it.
    It translates a ``Prompt`` into its API's request and the streamed reply into ``Chunk``
    objects, which ``Message.absorb`` folds.

    Attributes:
        retryable: The statuses worth another try: a timeout, a rate limit, an overloaded or
            failing server.
    """

    retryable: ClassVar[frozenset[int]] = frozenset({408, 429, 500, 502, 503, 504, 529})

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
    _client: httpx2.AsyncClient | None = PrivateAttr(default=None)

    @property
    def client(self) -> httpx2.AsyncClient:
        """The HTTP client it sends with: the one ``open`` gave it, or one opened on first use."""
        return self._client or self.open()

    def open(self, client: httpx2.AsyncClient | None = None) -> httpx2.AsyncClient:
        """Give the provider the HTTP client it sends with, and return it for the caller to close.

        Args:
            client: The client to send with. None opens one for ``base_url``.
        """
        self._client = client or httpx2.AsyncClient(
            base_url=self.base_url, timeout=self.timeout_seconds,
        )
        return self._client

    @asynccontextmanager
    async def send(
        self, path: str, body: dict[str, Any], headers: dict[str, str],
    ) -> AsyncGenerator[httpx2.Response]:
        """POST ``body`` to ``path``, and hold the streamed reply open while the caller reads it.

        A request that could not reach the API, or that the API answered with a ``retryable``
        status, is tried again up to ``retries`` times. A reply that has started streaming is not.

        Raises:
            ProviderError: The API answered with another error status, or every try failed.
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
                failure = ProviderError(
                    f"{self.name} answered {response.status_code}: {response.text}",
                    context={"provider": self.name, "status": response.status_code},
                )
                if response.status_code not in self.retryable:
                    raise failure
                asked = response.headers.get("retry-after", "")
                wait = float(asked) if asked.replace(".", "", 1).isdigit() else wait
            if attempt == self.retries:
                raise failure
            await asyncio.sleep(wait)

    @abstractmethod
    def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Send ``prompt`` and yield the reply as it streams.

        Raises:
            ProviderError: The provider refused the request or broke off the reply.
        """
