"""OstroException — the one root of every exception Ostro raises on purpose."""

from collections.abc import Mapping
from typing import Any, ClassVar


class OstroException(Exception):
    """Base for every Ostro exception.

    Attributes:
        code: Stable identifier a caller can switch on. Subclasses override it, and it never
            changes for one.
        default_message: The message used when none is given.
        message: A sentence a person or an agent can act on.
        context: Structured fields a program would inspect, such as the service involved.
    """

    code: ClassVar[str] = "ostro_error"
    default_message: ClassVar[str] = "Something went wrong in Ostro."

    def __init__(self, message: str | None = None, *, context: Mapping[str, Any] | None = None):
        self.message = message or self.default_message
        self.context = dict(context or {})
        super().__init__(self.message)
