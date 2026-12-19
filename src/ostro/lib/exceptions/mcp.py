"""Exceptions an MCP server connection raises."""

from typing import ClassVar

from ostro.lib.exceptions.base import OstroException


class MCPError(OstroException):
    """An MCP server failed a request, could not be reached, or reported a tool's error.

    Its context holds the method and, for an error the server sent, its code.
    """

    code: ClassVar[str] = "mcp_error"
    default_message: ClassVar[str] = "The MCP server failed the request."
