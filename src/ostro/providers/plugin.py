"""The provider plugin base: its configuration is the provider itself."""

from ostro.kernel import BasePlugin, Context
from ostro.providers.base import BaseProvider
from ostro.providers.models.provider_for import ProviderFor


class ProviderPlugin[P: BaseProvider](BasePlugin[P]):
    """Base for a provider's plugin, whose configuration is the provider itself."""

    async def apply(self, ctx: Context, config: P) -> None:
        """Open the provider's HTTP client, closed when the plugin stops, and answer lookups."""
        client = config.open()
        ctx.effect(client.aclose)
        ctx.on(ProviderFor, config.answer)
