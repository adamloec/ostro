"""The performance tests' fixtures: each reference model, and a run of a case on it."""

import os
from collections.abc import Awaitable, Callable
from typing import Any, ClassVar

import pytest

from ostro import Agent, Run, tool
from ostro.providers import Anthropic, OpenAI
from tests.performance.cases import Case


class Reference:
    """The models every case runs on: each provider's reference model.

    Attributes:
        models: Each vendor's provider class, its model, and the environment variable of its key.
    """

    models: ClassVar[dict[str, tuple[type[Anthropic] | type[OpenAI], str, str]]] = {
        "anthropic": (Anthropic, "claude-haiku-5-5", "ANTHROPIC_API_KEY"),
        "openai": (OpenAI, "gpt-5.4-nano", "OPENAI_API_KEY"),
    }


@pytest.fixture(params=list(Reference.models))
def vendor(request) -> str:
    return request.param


@pytest.fixture
def solve(vendor, recorded) -> Callable[[Case], Awaitable[Run[Any]]]:
    """Return a function running a case on the vendor's reference model, from its cassette.

    The case runs the way an application runs Ostro: a plain agent with the case's tools, from
    the case's earlier turns to its answer.
    """
    kind, model, variable = Reference.models[vendor]

    async def run(case: Case) -> Run[Any]:
        provider = kind(model=model, api_key=os.environ.get(variable, "replayed"))
        provider.open(recorded(f"{vendor}/{case.key}", provider.base_url))
        agent = Agent(
            provider=provider,
            instructions=case.instructions,
            tools=[tool(function) for function in case.tools],
            output=case.output,
        )
        return await agent.run(case.prompt, history=case.messages)

    return run
