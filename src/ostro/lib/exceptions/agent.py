"""Exceptions an agent raises while it runs."""

from typing import ClassVar

from ostro.lib.exceptions.base import OstroException


class OutputError(OstroException):
    """The model gave no final answer that fits the agent's output type within its turns.

    Its context holds the output type's name and the number of turns the run took.
    """

    code: ClassVar[str] = "output_error"
    default_message: ClassVar[str] = "The model gave no answer that fits the output type."


class LimitError(OstroException):
    """A run went past a limit its agent sets, such as its token budget.

    Its context holds the limit and how far the run had gone.
    """

    code: ClassVar[str] = "limit_error"
    default_message: ClassVar[str] = "The run went past one of its agent's limits."


class ConflictError(OstroException):
    """A session changed under a run: its store holds something else where the run writes next.

    Another run wrote to the session. Its context holds the session, and the place, counted from
    0, that the run was to write from.
    """

    code: ClassVar[str] = "conflict_error"
    default_message: ClassVar[str] = "Another run wrote to the session."
