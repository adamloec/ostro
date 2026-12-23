"""Protocols: how Ostro talks to other programs, each in a package of its own.

``BaseServer`` is what an agent takes tools from, whatever protocol it speaks.
"""

from ostro.core.server import BaseServer

__all__ = ["BaseServer"]
