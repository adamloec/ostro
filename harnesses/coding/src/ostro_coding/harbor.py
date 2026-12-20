r"""Harbor: the coding harness as an agent for Terminal-Bench and Harbor's other tasks.

Needs the ``ostro-coding[harbor]`` extra. The agent loop runs here, outside the task's container,
and the harness's tools act in the container through ``HarborWorkspace``. Terminal-Bench 4.1.1,
which is Harbor's revision 6, with its official samples, retries and timeouts::

    harbor run -d terminal-bench/terminal-bench@6 --official-config \
        -a ostro_coding.harbor:OstroCoding -m anthropic/claude-haiku-5-5
"""

import asyncio
import shlex
import tempfile
import time
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar

from harbor.agents.base import BaseAgent
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from pydantic import BaseModel, ConfigDict, Field, SkipValidation, TypeAdapter

from ostro import Agent
from ostro.kernel import Context, Kernel
from ostro.messages import Message, Usage
from ostro.plugins.workspaces import BaseWorkspace, Execution
from ostro.providers import Anthropic, OpenAI
from ostro_coding.harness import Coding


class HarborWorkspaceConfig(BaseModel):
    """The task's container, and the folder its paths start from."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    environment: SkipValidation[BaseEnvironment] = Field(
        description="The task's environment, started by Harbor and passed on as it is.",
    )
    root: str = Field(
        description="The folder relative paths start from and commands run in: the task's own.",
    )


class HarborWorkspace(BaseWorkspace[HarborWorkspaceConfig]):
    """A Harbor task's container: its files, and a shell in it, reached through Harbor.

    The container is the sandbox, so a path may be absolute and lead anywhere in it. A command
    runs under ``timeout`` when the container has it, so one past its time is stopped inside
    the container too, with what it wrote so far; Harbor gives up on it ``grace_seconds`` later.
    What a command starts in the background keeps running after it, as a task's server must.

    Attributes:
        provides: The service it is.
        grace_seconds: How long Harbor waits on a command past its own timeout.
        stopped_codes: The exit codes ``timeout`` gives a command it stopped.
    """

    provides: ClassVar[tuple[type, ...]] = (BaseWorkspace,)
    grace_seconds: ClassVar[int] = 30
    stopped_codes: ClassVar[frozenset[int]] = frozenset({124, 137})

    async def apply(self, ctx: Context, config: HarborWorkspaceConfig) -> None:
        """Provide this workspace, once it knows whether the container has ``timeout``."""
        await super().apply(ctx, config)
        found = await config.environment.exec("command -v timeout", timeout_sec=10)
        self.timing = found.return_code == 0

    def path(self, path: str) -> str:
        """Return where ``path`` leads in the container: from the root, unless it is absolute."""
        return str(PurePosixPath(self.config.root) / path)

    async def read(self, path: str) -> bytes:
        """Return the file at ``path``, copied out of the container."""
        found = self.path(path)
        if not await self.config.environment.is_file(found):
            raise FileNotFoundError(f"No file is at {path}")
        with tempfile.TemporaryDirectory() as folder:
            local = Path(folder) / "file"
            await self.config.environment.download_file(found, local)
            return await asyncio.to_thread(local.read_bytes)

    async def write(self, path: str, data: bytes) -> None:
        """Write ``data`` to the file at ``path``, copied into the container, folders made."""
        found = self.path(path)
        parent = shlex.quote(str(PurePosixPath(found).parent))
        await self.config.environment.exec(f"mkdir -p {parent}", timeout_sec=10)
        with tempfile.TemporaryDirectory() as folder:
            local = Path(folder) / "file"
            await asyncio.to_thread(local.write_bytes, data)
            await self.config.environment.upload_file(local, found)

    async def execute(self, command: str, timeout_seconds: float) -> Execution:
        """Run ``command`` in bash at the root, its standard error joined to its output."""
        seconds = max(1, round(timeout_seconds))
        shell = f"bash -c {shlex.quote(command)} 2>&1"
        timed = f"timeout -k 5 {seconds} {shell}" if self.timing else shell
        started = time.monotonic()
        try:
            ran = await self.config.environment.exec(
                timed, cwd=self.config.root, timeout_sec=seconds + self.grace_seconds,
            )
        except RuntimeError:
            return Execution(exit_code=None, output="")
        late = time.monotonic() - started >= seconds
        stopped = late and ran.return_code in self.stopped_codes
        output = (ran.stdout or "") + (ran.stderr or "")
        return Execution(exit_code=None if stopped else ran.return_code, output=output)


class OstroOptions(AgentOptions):
    """What a run of the coding harness on Harbor takes with ``--ak``.

    A Terminal-Bench 4 task gives the agent eight hours, so neither default ends a run before the
    task's own timeout does: turns are many, and a long conversation is compacted.
    """

    max_turns: int = Field(default=1_000, description="The most replies one task's run asks for.")
    compact_at_tokens: int | None = Field(
        default=150_000,
        description="The size, in tokens, at which the conversation is compacted. None never "
        "compacts.",
    )


class OstroCoding(BaseAgent):
    """The coding harness on a Harbor task: the agent loop here, its tools in the container.

    ``-m`` names the provider and model, such as ``anthropic/claude-haiku-5-5`` or
    ``openai/gpt-5.4-nano``, and the key comes from ``ANTHROPIC_API_KEY`` or ``OPENAI_API_KEY``.
    The task's tokens and cost are reported as the run goes, and its messages are kept in the
    trial's logs as ``ostro-messages.json``.

    Attributes:
        options_model: What ``--ak`` may set.
        providers: Each vendor's provider and the environment variable of its key.
    """

    options_model: ClassVar[type[AgentOptions] | None] = OstroOptions
    providers: ClassVar[dict[str, tuple[type[Anthropic] | type[OpenAI], str]]] = {
        "anthropic": (Anthropic, "ANTHROPIC_API_KEY"),
        "openai": (OpenAI, "OPENAI_API_KEY"),
    }

    @staticmethod
    def name() -> str:
        """The agent's name in Harbor's results."""
        return "ostro-coding"

    def version(self) -> str | None:
        """The installed version of the coding harness."""
        return version("ostro-coding")

    async def setup(self, environment: BaseEnvironment) -> None:
        """Install nothing: the agent runs outside the container."""

    async def run(self, instruction: str, environment: BaseEnvironment, context: Any) -> None:
        """Run the coding harness on the task, reporting its tokens and cost as it goes."""
        vendor, _, model = (self.model_name or "").partition("/")
        kind, variable = self.providers[vendor]
        provider = kind(model=model, api_key=self._get_env(variable) or "")
        options = self.options if isinstance(self.options, OstroOptions) else OstroOptions()
        root = ((await environment.exec("pwd", timeout_sec=10)).stdout or "/").strip()
        agent = Agent(
            name="ostro-coding",
            provider=provider,
            max_turns=options.max_turns,
            compact_at_tokens=options.compact_at_tokens,
        )
        workspace = HarborWorkspaceConfig(environment=environment, root=root)
        async with Kernel() as kernel:
            await kernel.load(HarborWorkspace, workspace)
            await kernel.load(Coding)
            run = agent.stream(instruction, kernel=kernel)
            try:
                async for _ in run:
                    OstroCoding.count(context, run.usage)
            finally:
                OstroCoding.count(context, run.usage)
                kept = TypeAdapter(list[Message]).dump_json(run.messages, indent=2)
                await asyncio.to_thread((self.logs_dir / "ostro-messages.json").write_bytes, kept)

    @staticmethod
    def count(context: AgentContext, usage: Usage) -> None:
        """Report ``usage`` on Harbor's context: input tokens include those read from cache."""
        context.n_input_tokens = (
            usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens
        )
        context.n_cache_tokens = usage.cache_read_tokens
        context.n_output_tokens = usage.output_tokens
        context.cost_usd = usage.cost_usd
