"""Exceptions the provider adapters raise."""

from typing import ClassVar

from ostro.lib.exceptions.base import OstroException


class ProviderError(OstroException):
    """A model provider refused a request or broke off a reply.

    Its context holds the provider's name and, for an HTTP failure, the status code.
    """

    code: ClassVar[str] = "provider_error"
    default_message: ClassVar[str] = "The model provider returned an error."
