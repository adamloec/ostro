"""Event bases: a signal every listener hears, a call wrappers surround, a query answered once."""


class Signal:
    """Base for an event that every listener hears, in the order they registered."""


class Call[R]:
    """Base for an event that a core handles and wrappers surround.

    ``R`` is what the core returns. A wrapper receives the event and ``proceed``. It may pass a
    changed event to ``proceed``, answer without calling it, or change what comes back. The
    first wrapper registered is the outermost.
    """


class Query[R]:
    """Base for an event answered by the first responder that returns something other than None.

    ``R`` is the type of the answer. Responders are asked in the order they registered.
    """
