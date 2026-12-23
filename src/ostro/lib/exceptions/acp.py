"""Exceptions a connection to an agent's program raises."""

from typing import ClassVar

from ostro.lib.exceptions.base import OstroException


class ACPError(OstroException):
    """An agent's program refused a request, ended in the middle of one, or could not be started.

    Its context holds the method and, for an error the program sent, its code.
    """

    code: ClassVar[str] = "acp_error"
    default_message: ClassVar[str] = "The agent's program failed the request."
