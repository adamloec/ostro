"""Errors of a project kept in git."""

from typing import ClassVar

from ostro.lib.exceptions.base import OstroException


class GitError(OstroException):
    """A durable run's project could not be opened, kept or brought back.

    Its context holds the end of what the command that failed wrote, as ``output``.
    """

    code: ClassVar[str] = "git_error"
    default_message: ClassVar[str] = "The project's git repository failed."
