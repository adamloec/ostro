"""Tool servers — where an agent gets tools another process has."""

from abc import ABC, abstractmethod
from types import TracebackType
from typing import Self

from pydantic import BaseModel

from ostro.core.tools import Tool


class BaseServer(BaseModel, ABC):
    """Base for a server an agent takes tools from, whatever protocol it speaks.

    In an agent's tools, each run opens the server and closes it when the run ends. Open it with
    ``async with`` to keep one connection across runs.
    """

    @abstractmethod
    async def tools(self) -> list[Tool]:
        """Return the server's tools, each calling the server when the model uses it."""

    @abstractmethod
    async def __aenter__(self) -> Self: ...

    @abstractmethod
    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...
