"""The provider seam: every model adapter streams a ``Prompt`` back as chunks, found by name."""

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Self

import httpx2

from ostro.kernel import Query
from ostro.messages import Chunk
from ostro.providers.models import Prompt


class BaseProvider(ABC):
    """Base for a model provider adapter.

    An adapter translates a ``Prompt`` into its API's request and the API's streamed reply into
    ``Chunk`` objects, which ``Message.absorb`` folds into the reply. Its plugin registers
    ``answer`` for ``ProviderFor``, so the agent loop finds it by provider name.

    Attributes:
        name: The provider name it answers for.
        client: The HTTP client it sends requests with; its plugin closes it.
    """

    def __init__(self, name: str, client: httpx2.AsyncClient) -> None:
        self.name = name
        self.client = client

    @abstractmethod
    def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Send ``prompt`` and yield the reply as it streams.

        Raises:
            ProviderError: The provider refused the request or broke off the reply.
        """

    async def answer(self, query: ProviderFor) -> Self | None:
        """Answer a provider lookup with this provider when the name is its own."""
        return self if query.name == self.name else None


@dataclass(frozen=True)
class ProviderFor(Query[BaseProvider]):
    """Asks which provider serves a provider name, the prefix of ``anthropic:claude-opus-5-5``."""

    name: str
