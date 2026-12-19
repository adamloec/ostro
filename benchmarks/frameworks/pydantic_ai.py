"""pydantic-ai, run the way its own documentation runs it."""

import functools
from collections.abc import Awaitable, Callable
from typing import ClassVar

import httpx2
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models import Model as PydanticModel
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider

from benchmarks.cases import Case
from benchmarks.frameworks.base import BaseFramework, Model, Outcome
from ostro.messages import Usage


class PydanticAI(BaseFramework):
    """pydantic-ai: an agent with the case's tools as plain function tools, run streaming.

    A tool's error reaches the model as ``ModelRetry``, which is how pydantic-ai has a model
    correct a call; an error it does not wrap ends the run. The run goes through
    ``run_stream_events``, so every request streams, as Ostro's do. Its defaults stand, and two
    of them shape the results: a tool may fail once before the run ends, and on OpenAI's
    Responses API it lets OpenAI store each response, which by itself about doubled a run's
    time when measured, where Ostro sends ``store: false``.
    """

    name: ClassVar[str] = "pydantic-ai"

    async def solve(self, case: Case, model: Model) -> Outcome:
        """Run the case with an agent on the vendor's model class and its own HTTP client."""
        history: list[ModelMessage] = [
            message
            for asked, answered in case.history
            for message in (
                ModelRequest(parts=[UserPromptPart(content=asked)]),
                ModelResponse(parts=[TextPart(content=answered)]),
            )
        ]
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
            agent = Agent(
                llm,
                instructions=case.instructions or None,
                tools=[PydanticAI.retrying(function) for function in case.tools],
                output_type=case.output,
            )
            async with agent.run_stream_events(case.prompt, message_history=history) as events:
                async for _ in events:
                    pass
            result = events.result
        assert result is not None
        used = result.usage
        names = {function.__name__ for function in case.tools}
        calls = [
            part
            for message in result.new_messages()
            for part in message.parts
            if isinstance(part, ToolCallPart) and part.tool_name in names
        ]
        usage = Usage(
            input_tokens=used.input_tokens - used.cache_read_tokens - used.cache_write_tokens,
            output_tokens=used.output_tokens,
            cache_read_tokens=used.cache_read_tokens,
            cache_write_tokens=used.cache_write_tokens,
        )
        return Outcome(result.output, used.requests, len(calls), usage)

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
