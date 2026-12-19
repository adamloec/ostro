"""Providers — the base every model API adapter extends."""

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator

import httpx2
from pydantic import BaseModel, Field, PrivateAttr

from ostro.messages import Chunk
from ostro.providers.prompt import Prompt


class BaseProvider(BaseModel, ABC):
    """Base for a model provider: the model it asks for, its key, and how it talks to its API.

    A provider is configured like any pydantic model, and an agent is given one. ``open`` gives
    it the HTTP client it sends with; one never opened opens its own on first use and keeps it.
    It translates a ``Prompt`` into its API's request and the streamed reply into ``Chunk``
    objects, which ``Message.absorb`` folds.
    """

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

    @abstractmethod
    def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Send ``prompt`` and yield the reply as it streams.

        Raises:
            ProviderError: The provider refused the request or broke off the reply.
        """
