"""VLLM — an agent powered by an open model that runs on this machine."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from contextlib import aclosing
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import httpx2
from pydantic import Field

from ostro.core.messages import Chunk
from ostro.core.prompt import Prompt
from ostro.core.provider import Capability, ListedModel, ModelInfo, Price
from ostro.providers.apis import OpenAIChat
from ostro.providers.vllm.models import OpenModel, Progress
from ostro.providers.vllm.server import VLLMServer

if TYPE_CHECKING:
    from ostro.providers.vllm.hub import HuggingFace


class VLLM(OpenAIChat):
    """Runs an open model from Hugging Face on this machine, with vLLM.

    It needs the ``ostro[vllm]`` extra. The first reply downloads the model if it is not there, and
    loads it. ``download`` and ``start`` do each ahead of time. Providers that load a model the
    same way share it, and it stays loaded until ``stop``, or until this process ends.

    Attributes:
        capabilities: What it supports, with its reference model, Qwen3.5-4B.
        models: None is listed: a local model costs nothing, and ``context_window`` is set here.
        formats: How a model writes a tool call or its thinking, told by a mark in its chat
            template: the mark, and the names of vLLM's parsers for each. The first found counts.
        answering: What a model whose answer has a schema is told, before the schema.
    """

    capabilities: ClassVar[frozenset[Capability]] = frozenset(
        {
            Capability.STRUCTURED_OUTPUT,
            Capability.SAMPLING,
            Capability.STOP_SEQUENCES,
            Capability.PROMPT_CACHE,
        },
    )
    models: ClassVar[dict[str, ModelInfo]] = {}
    formats: ClassVar[dict[str, dict[str, str]]] = {
        "tool": {
            "<arg_key>": "glm47",
            "<function=": "qwen3_coder",
            "<|tool_call>": "gemma4",
            "<|channel|>": "openai",
            "[TOOL_CALLS]": "mistral",
            "<tool_call>": "hermes",
            "ipython": "llama3_json",
        },
        "reasoning": {
            "<arg_key>": "glm45",
            "<|channel>": "gemma4",
            "<|channel|>": "openai_gptoss",
            "[THINK]": "mistral",
            "<think>": "qwen3",
        },
    }

    answering: ClassVar[str] = (
        "Your final answer is JSON alone, with no other text and no code fence. It matches this "
        "JSON schema:"
    )

    name: str = Field(default="vllm", description="The provider's name, in its errors.")
    model: str = Field(
        description="The model, by its name on Hugging Face, or the path of a folder that holds "
        "one. On a Mac, take one converted for it, such as mlx-community/Qwen3.5-4B-MLX-4bit.",
    )
    base_url: str = Field(
        default="http://vllm/v1",
        description="Unused: it answers on a socket of its own. For a vLLM that already runs "
        "somewhere, use OpenAIChat.",
    )
    price: Price | None = Field(
        default=Price(input=0, output=0), description="Nothing: the model runs here.",
    )
    context_window: int | None = Field(
        default=32_768,
        gt=0,
        description="The most tokens a conversation may have, prompt and reply together. More "
        "takes more memory. None takes all the model was made for.",
    )
    memory: float = Field(
        default=0.8,
        gt=0,
        le=1,
        description="The share of the memory a GPU can have that the model may take, "
        "conversations included. Lower it when other programs slow down.",
    )
    parallel: int | None = Field(
        default=None,
        gt=0,
        description="The most replies written at once. None leaves it to vLLM. More wait.",
    )
    tool_parser: str | None = Field(
        default=None,
        description="How the model writes tool calls, by vLLM's name for it. None reads it off "
        "the model's chat template.",
    )
    reasoning_parser: str | None = Field(
        default=None,
        description="How the model marks its thinking, by vLLM's name for it. None reads it off "
        "the model's chat template.",
    )
    options: list[str] = Field(
        default_factory=list,
        description="Any other options for vLLM's serve command, as on its command line.",
    )
    thinking: bool | None = Field(
        default=None,
        description="Whether the model thinks before it answers, for one that can do both. None "
        "leaves it as the model does by default.",
    )
    top_k: int | None = Field(
        default=None, description="How many of the likeliest tokens the model samples from.",
    )
    min_p: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="The least likely a token may be, as a share of the likeliest one.",
    )
    repetition_penalty: float | None = Field(
        default=None, gt=0, description="Above 1, what was written before is less likely again.",
    )
    seed: int | None = Field(default=None, description="Makes the sampling repeatable.")

    @staticmethod
    def hub() -> type[HuggingFace]:
        """Return where models come from. Its library comes with vLLM.

        Raises:
            ProviderError: The ``ostro[vllm]`` extra is missing.
        """
        VLLMServer.check()
        from ostro.providers.vllm.hub import HuggingFace

        return HuggingFace

    @classmethod
    async def search(cls, text: str, limit: int = 20) -> list[OpenModel]:
        """Return the models on Hugging Face that match ``text``, the most downloaded first.

        On a Mac, those are models converted for it.

        Raises:
            ProviderError: Hugging Face could not be reached, or there is no GPU to run them on.
        """
        return await cls.hub().search(text, limit)

    async def list_models(self) -> list[ListedModel]:
        """Return the chat models that are on this machine whole. ``search`` finds others.

        Raises:
            ProviderError: The ``ostro[vllm]`` extra is missing.
        """
        kept = await asyncio.to_thread(self.hub().kept)
        return [
            ListedModel(id=id, name=id.rpartition("/")[2])
            for id, folder in kept.items()
            if self.template(folder)
        ]

    @property
    def server(self) -> VLLMServer:
        """What runs the model, shared by every provider that loads it the same way."""
        way = (
            self.model, self.context_window, self.memory, self.parallel, self.tool_parser,
            self.reasoning_parser, *self.options,
        )
        return VLLMServer.servers.setdefault(way, VLLMServer())

    @property
    def address(self) -> str:
        """Where the model answers while it runs: a socket on this machine."""
        return f"unix:{self.server.socket}"

    @property
    def loaded(self) -> bool:
        """Whether the model is in memory and answers."""
        return self.server.running and self.server.loaded

    @property
    def downloaded(self) -> bool:
        """Whether the model is on this machine whole."""
        return self.hub().folder(self.model) is not None

    async def download(self) -> AsyncGenerator[Progress]:
        """Download the model, unless it is there, and yield how far it is.

        One that was broken off goes on where it was.

        Raises:
            ProviderError: There is no such model, its owner has to let you have it first, or it
                did not arrive.
        """
        if not self.downloaded:
            async with aclosing(self.hub().download(self.model)) as progress:
                async for step in progress:
                    yield step

    async def start(self) -> None:
        """Load the model, unless it is, first downloading it if it is not there.

        Raises:
            ProviderError: One of these failed, or the model needs more memory than is free.
        """
        if self.loaded:
            return
        async for _ in self.download():
            pass
        folder = self.hub().folder(self.model)
        if folder is None:
            raise VLLMServer.failure(f"{self.model} is not on this machine whole")
        await self.server.start(folder, self.command(folder))

    async def stop(self) -> None:
        """Take the model out of memory, for every provider that shares it."""
        await self.server.stop()

    def command(self, folder: Path) -> list[str]:
        """Return the options that load the model in ``folder`` as this provider is set."""
        options = [
            "--served-model-name", self.model,
            "--gpu-memory-utilization", str(self.memory),
            "--enable-prompt-tokens-details",
        ]
        if self.context_window is not None:
            options += ["--max-model-len", str(self.context_window)]
        if self.parallel is not None:
            options += ["--max-num-seqs", str(self.parallel)]
        if tools := self.tool_parser or self.parser("tool", folder):
            options += ["--enable-auto-tool-choice", "--tool-call-parser", tools]
        if thinking := self.reasoning_parser or self.parser("reasoning", folder):
            options += ["--reasoning-parser", thinking]
        return [*options, *self.options]

    def parser(self, kind: str, folder: Path) -> str | None:
        """Return vLLM's parser for how the model writes ``kind``, or None when none is known."""
        template = self.template(folder)
        return next((name for mark, name in self.formats[kind].items() if mark in template), None)

    @staticmethod
    def template(folder: Path) -> str:
        """Return how the model in ``folder`` is told a conversation, or nothing for no chat."""
        written, settings = folder / "chat_template.jinja", folder / "tokenizer_config.json"
        template = written.read_text() if written.exists() else ""
        if not template and settings.exists():
            told = json.loads(settings.read_text()).get("chat_template")
            template = json.dumps(told, ensure_ascii=False) if told else ""
        return template

    def connect(self) -> httpx2.AsyncClient:
        """Return a new HTTP client for the model's socket."""
        return httpx2.AsyncClient(
            transport=httpx2.AsyncHTTPTransport(uds=str(self.server.socket)),
            base_url=self.base_url,
            timeout=self.timeout_seconds,
        )

    async def stream(self, prompt: Prompt) -> AsyncGenerator[Chunk]:
        """Load the model if it is not, then yield its reply as it writes it.

        Raises:
            ProviderError: The model could not be loaded, or refused the request.
        """
        if self._client is None:
            await self.start()
        async with aclosing(super().stream(prompt)) as chunks:
            async for chunk in chunks:
                yield chunk

    def body(self, prompt: Prompt) -> dict[str, Any]:
        """Return the request body for ``prompt``, with the settings only open models take.

        The model is told the schema its answer must match, which vLLM keeps from it. vLLM holds a
        reply to the schema from its first word, which rules out a call, so it is asked to only
        when there are no tools to call. Any other answer is checked by the run.
        """
        own = {
            "top_k": self.top_k,
            "min_p": self.min_p,
            "repetition_penalty": self.repetition_penalty,
            "seed": self.seed,
            "chat_template_kwargs": None if self.thinking is None else {
                "enable_thinking": self.thinking,
            },
        }
        body = super().body(prompt) | {k: v for k, v in own.items() if v is not None}
        if prompt.output is not None:
            if prompt.tools and prompt.use_tools:
                del body["response_format"]
            told = f"{self.answering}\n{json.dumps(prompt.output)}"
            first, *others = body["messages"]
            if first["role"] == "system" and isinstance(first["content"], str):
                system = {"role": "system", "content": f"{first['content']}\n\n{told}"}
                body["messages"] = [system, *others]
            else:
                body["messages"] = [{"role": "system", "content": told}, first, *others]
        return body
