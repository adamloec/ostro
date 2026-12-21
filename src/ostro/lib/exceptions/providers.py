"""Exceptions the provider adapters raise."""

from collections.abc import Mapping
from typing import Any, ClassVar

from ostro.lib.exceptions.base import OstroException


class ProviderError(OstroException):
    """A model provider refused a request or broke off a reply.

    Its context holds the provider's name and, for an HTTP failure, the status code.

    Attributes:
        retryable: Whether trying again could succeed: true for a connection that failed, a
            rate limit, a failing server or a reply broken off midway; false for a request the
            provider refuses as it stands, such as one with a bad key, an unknown model, too
            long a prompt, or on an account whose quota is spent.
    """

    code: ClassVar[str] = "provider_error"
    default_message: ClassVar[str] = "The model provider returned an error."

    def __init__(
        self,
        message: str | None = None,
        *,
        context: Mapping[str, Any] | None = None,
        retryable: bool = True,
    ) -> None:
        super().__init__(message, context=context)
        self.retryable = retryable
