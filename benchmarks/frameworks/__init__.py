"""One adapter per framework under test, each running a task its own way."""

from benchmarks.frameworks.base import BaseFramework, Model, Outcome
from benchmarks.frameworks.ostro import Ostro
from benchmarks.frameworks.pydantic_ai import PydanticAI, TunedPydanticAI

__all__ = ["BaseFramework", "Model", "Ostro", "Outcome", "PydanticAI", "TunedPydanticAI"]
