"""pydantic-ai, run the way its own documentation runs it."""

import functools
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, ClassVar

import httpx2
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models import Model as PydanticModel
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIResponsesModel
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

    async def solve(self, task: Task, model: Model, history: Sequence[Any] = ()) -> Outcome:
        """Run the task with an agent on the vendor's model class and its own HTTP client."""
        async with httpx2.AsyncClient(timeout=600, transport=model.transport) as client:
            llm: PydanticModel = (
                AnthropicModel(
                    model.name,
                    provider=AnthropicProvider(api_key=model.api_key, http_client=client),
                )
                if model.vendor == "anthropic"
                else OpenAIResponsesModel(
                    model.name, provider=OpenAIProvider(api_key=model.api_key, http_client=client),
                )
            )
            tools = [PydanticAI.retrying(function) for function in task.tools]
            agent = Agent(llm, tools=tools, output_type=task.output)
            result = await agent.run(task.prompt, message_history=list(history))
        used = result.usage
        usage = Usage(
            input_tokens=used.input_tokens - used.cache_read_tokens - used.cache_write_tokens,
            output_tokens=used.output_tokens,
            cache_read_tokens=used.cache_read_tokens,
            cache_write_tokens=used.cache_write_tokens,
        )
        return Outcome(output=result.output, requests=used.requests, usage=usage)

    def conversation(self, messages: int) -> list[Any]:
        """Return the earlier conversation as pydantic-ai requests and responses."""
        return [
            ModelRequest(parts=[UserPromptPart(content=f"Earlier question {index}.")])
            if index % 2 == 0
            else ModelResponse(parts=[TextPart(content=f"Earlier answer {index}.")])
            for index in range(messages)
        ]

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
