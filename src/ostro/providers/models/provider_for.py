"""The provider lookup: asks which provider serves a name."""

from dataclasses import dataclass

from ostro.kernel import Query
from ostro.providers.base import BaseProvider


@dataclass(frozen=True)
class ProviderFor(Query[BaseProvider]):
    """Asks which provider serves a provider name, the prefix of ``anthropic:claude-opus-5-5``."""

    name: str
