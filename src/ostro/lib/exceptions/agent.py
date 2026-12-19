"""Exceptions an agent raises while it runs."""

from typing import ClassVar

from ostro.lib.exceptions.base import OstroException


class OutputError(OstroException):
    """The model gave no final answer that fits the agent's output type within its turns.

    Its context holds the output type's name and the number of turns the run took.
    """

    code: ClassVar[str] = "output_error"
    default_message: ClassVar[str] = "The model gave no answer that fits the output type."
