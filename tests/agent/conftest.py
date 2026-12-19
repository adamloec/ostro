"""Shared by the agent tests: an echo tool any test can make."""

import pytest
from pydantic import BaseModel, Field

from ostro.agent import Tool


class EchoArgs(BaseModel):
    words: str = Field(description="What to say back.")


async def echo(arguments: EchoArgs) -> str:
    return arguments.words


@pytest.fixture
def make_tool():
    """Return a function making a tool named ``name`` around ``function``."""

    def make(name: str = "echo", function=echo) -> Tool:
        return Tool(name, "Say the words back.", EchoArgs, function)

    return make
