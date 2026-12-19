"""The provider base: a configured adapter that streams a ``Prompt`` back as chunks."""

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Self

import httpx2
from pydantic import BaseModel, Field, PrivateAttr, SecretStr

from ostro.messages import Chunk
from ostro.providers.models.prompt import Prompt

if TYPE_CHECKING:
    from ostro.providers.models.provider_for import ProviderFor


class BaseProvider(BaseModel, ABC):
    """Base for a model provider adapter: its settings, and how it talks to its API.

    A provider is configured like any pydantic model, and ``open`` gives it the HTTP client it
    sends with. It translates a ``Prompt`` into its API's request and the streamed reply into
    ``Chunk`` objects, which ``Message.absorb`` folds. Its plugin opens it and registers
    ``answer`` for ``ProviderFor``, so the agent loop finds it by name.
    """

    name: str = Field(
        description="The name it answers for: the prefix of ``anthropic:claude-opus-5-5``.",
    )
    api_key: SecretStr = Field(default=SecretStr(""), description="The API key, sent when set.")
    base_url: str = Field(description="The API's address.")
    timeout_seconds: float = Field(default=600, description="How long one request may take.")
    _client: httpx2.AsyncClient | None = PrivateAttr(default=None)

    @property
    def client(self) -> httpx2.AsyncClient:
        """The HTTP client ``open`` gave it.

        Raises:
            RuntimeError: The provider has not been opened.
        """
        if self._client is None:
            raise RuntimeError(f"Open the {self.name} provider before streaming from it")
        return self._client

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

    async def answer(self, query: ProviderFor) -> Self | None:
        """Answer a provider lookup with this provider when the name is its own."""
        return self if query.name == self.name else None
