"""pydantic-ai, run the way its own documentation runs it."""

import functools
from collections.abc import Awaitable, Callable
from typing import ClassVar

from pydantic_ai import Agent, ModelRetry
from pydantic_ai.models import Model as PydanticModel
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider

from benchmarks.frameworks.base import BaseFramework, Model, Outcome
from benchmarks.tasks import Task
from ostro.messages import Usage


class PydanticAI(BaseFramework):
    """pydantic-ai: an agent with the task's tools as plain function tools.

    A tool's error reaches the model as ``ModelRetry``, which is how pydantic-ai has a model
    correct a call; an error it does not wrap ends the run.
    """

    name: ClassVar[str] = "pydantic-ai"

    async def solve(self, task: Task, model: Model) -> Outcome:
        """Run the task with an agent on the vendor's model class."""
        llm: PydanticModel = (
            AnthropicModel(model.name, provider=AnthropicProvider(api_key=model.api_key))
            if model.vendor == "anthropic"
            else OpenAIChatModel(model.name, provider=OpenAIProvider(api_key=model.api_key))
        )
        tools = [PydanticAI.retrying(function) for function in task.tools]
        agent = Agent(llm, tools=tools, output_type=task.output)
        result = await agent.run(task.prompt)
        used = result.usage
        usage = Usage(
            input_tokens=used.input_tokens - used.cache_read_tokens - used.cache_write_tokens,
            output_tokens=used.output_tokens,
            cache_read_tokens=used.cache_read_tokens,
            cache_write_tokens=used.cache_write_tokens,
        )
        return Outcome(output=result.output, requests=used.requests, usage=usage)

    @staticmethod
    def retrying(function: Callable[..., Awaitable[str]]) -> Callable[..., Awaitable[str]]:
        """Return ``function`` with its errors raised as ``ModelRetry``, for the model to read."""

        @functools.wraps(function)
        async def run(*args: object, **kwargs: object) -> str:
            try:
                return await function(*args, **kwargs)
            except Exception as error:
                raise ModelRetry(str(error)) from error

        return run
