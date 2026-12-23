"""Exceptions the account of an outside agent raises."""

from typing import ClassVar

from ostro.lib.exceptions.base import OstroException


class SignInError(OstroException):
    """An outside agent could not be signed in, or could not say whether it is.

    Its context holds the program that was asked and, once it answered, the method it signs in by.
    """

    code: ClassVar[str] = "sign_in_error"
    default_message: ClassVar[str] = "The agent could not be signed in."


class SignedOutError(SignInError):
    """Nobody is signed in to an outside agent, and signing in puts it right."""

    code: ClassVar[str] = "signed_out_error"
    default_message: ClassVar[str] = "Nobody is signed in to the agent."
