"""Providers — the base of whatever powers an agent, and what is known of its models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Awaitable, Callable
from enum import StrEnum
from typing import TYPE_CHECKING, ClassVar, Self

from pydantic import BaseModel, Field, model_validator

from ostro.core.messages import Chunk, ToolCall, Usage
from ostro.core.prompt import Prompt

if TYPE_CHECKING:
    from ostro.core.program import BaseProgram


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
    """It sums a conversation up itself when asked. Without it, Ostro asks the model to."""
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


class ListedModel(BaseModel):
    """A model a provider can be asked for."""

    id: str = Field(description="What the provider takes as its ``model``.")
    name: str = Field(description="What the model is called, for people.")


class BaseProvider(BaseModel, ABC):
    """Base for what powers an agent: a model behind an API, or a program with a loop of its own.

    A provider is configured like any pydantic model, and an agent is given one. It turns each
    ``Prompt`` into a reply, streamed as ``Chunk`` objects, which ``Message.absorb`` folds.

    Attributes:
        capabilities: What it does natively. None here; each provider names its own.
        long_tokens: The size, in tokens, at which a conversation is worth summing up on any
            model.
        models: What is known of each model it can ask for, by id: none here.
    """

    models: ClassVar[dict[str, ModelInfo]] = {}
    capabilities: ClassVar[frozenset[Capability]] = frozenset()
    long_tokens: ClassVar[int] = 150_000

    name: str = Field(description="The provider's name, as its errors report it.")
    model: str = Field(description="The model it asks for, by the provider's own id.")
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

    @model_validator(mode="after")
    def listed(self) -> Self:
        """Take the model's price and window from ``models`` where none was given."""
        info = self.models.get(self.model, ModelInfo())
        self.price = self.price or info.price
        self.context_window = self.context_window or info.context_window
        return self

    @property
    def compacts(self) -> bool:
        """Whether the model sums a conversation up when the prompt asks it to ``summarize``."""
        return Capability.COMPACTION in self.capabilities

    @property
    def compact_at_tokens(self) -> int | None:
        """The size, in tokens, at which an agent sums a conversation up unless it says otherwise.

        That is ``long_tokens``, or four fifths of the prompt size at which the model starts to
        cost more or of its context window, when either is less. The fifth left over is room for
        the next reply and what its tools return. A provider whose program sums up its own
        conversation overrides it with None, which never does.
        """
        ends = [self.context_window, self.price and self.price.long_from_tokens]
        return min([self.long_tokens, *(end * 4 // 5 for end in ends if end)])

    def charge(self, usage: Usage | None) -> Usage | None:
        """Return ``usage`` with what it cost, when the model's price is known."""
        if usage is None or self.price is None:
            return usage
        return usage.model_copy(update={"cost_usd": self.price.cost(usage)})

    @property
    def address(self) -> str | None:
        """Where the API it asks is, for traces to name, or None for one that asks none itself."""
        return None

    def program(
        self, perform: Callable[[ToolCall], Awaitable[object]],
    ) -> BaseProgram | None:
        """Return the program that answers a run, not started yet, or None when an API does.

        Each run has one of its own. Making it does no I/O, so a durable run's workflow can ask
        whether there is one.

        Args:
            perform: What the program calls to have the run take a tool call it makes outside
                its reply. The call's final result comes to ``settle``.
        """
        return None

    async def list_models(self) -> list[ListedModel]:
        """Return the models it can be asked for: here, those that ``models`` lists.

        A provider that can ask for them overrides this. Which one its own ``model`` is makes no
        difference.

        Raises:
            ProviderError: The provider could not be asked.
        """
        return [ListedModel(id=id, name=id) for id in self.models]

    @abstractmethod
    def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Send ``prompt`` and yield the reply as it streams.

        Raises:
            ProviderError: The provider refused the request or broke off the reply.
        """
