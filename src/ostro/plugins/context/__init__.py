"""Context plugins: what each request's transcript tells the model about itself."""

from ostro.plugins.context.inherited import InheritedHistory

__all__ = ["InheritedHistory"]
