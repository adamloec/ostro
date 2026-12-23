"""vLLM as a program of its own: one for each way a model is loaded."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import ClassVar, Self

import httpx2
from pydantic import BaseModel, Field

from ostro.lib.exceptions import ProviderError


class Memory(BaseModel):
    """The memory a model can load in: a Mac's own, or that of the NVIDIA GPUs of a machine."""

    total_bytes: int = Field(
        description="All a model could have, with nothing else running. macOS lets its GPU hold "
        "about two thirds of a Mac's.",
    )
    free_bytes: int = Field(description="What no program is using now.")

    @classmethod
    async def read(cls) -> Self:
        """Return this machine's memory as it is now.

        Raises:
            ProviderError: It is no Mac, and no NVIDIA GPU was found.
        """
        return await asyncio.to_thread(cls.mac if sys.platform == "darwin" else cls.nvidia)

    @classmethod
    def mac(cls) -> Self:
        """Return a Mac's memory. Free is what is unused, and what was but can be let go."""
        page = os.sysconf("SC_PAGE_SIZE")
        said = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
        pages = {name: int(count) for name, count in re.findall(r"Pages (\w+):\s+(\d+)", said)}
        free = sum(pages[name] for name in ("free", "inactive", "speculative"))
        total = os.sysconf("SC_PHYS_PAGES") * page
        return cls(total_bytes=total * 2 // 3, free_bytes=free * page)

    @classmethod
    def nvidia(cls) -> Self:
        """Return the memory of the first NVIDIA GPU, the one vLLM loads a model on."""
        asking = ["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,nounits"]
        try:
            said = subprocess.run(asking, capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError) as error:
            raise VLLMServer.failure("No NVIDIA GPU was found, which vLLM needs here") from error
        total, free = (int(size) * 2**20 for size in said.splitlines()[1].split(","))
        return cls(total_bytes=total, free_bytes=free)


class VLLMServer:
    """One model loaded by vLLM, for every provider in this process that asks for the same.

    vLLM runs beside this process, so a model can be taken out of memory, and one that crashes
    takes nothing with it. It answers on a socket in a folder only this user can open, and on no
    network port. vLLM opens some for its own parts, which only this machine can reach. It ends
    with this process, however that ends.

    Attributes:
        servers: Every server asked for, by how its model is loaded.
        loading_seconds: How long a model may take to load.
        env: What vLLM is run with: it fetches nothing, and reports nothing of how it is used.
    """

    servers: ClassVar[dict[tuple[object, ...], VLLMServer]] = {}
    loading_seconds: ClassVar[float] = 1800
    env: ClassVar[dict[str, str]] = {
        "DO_NOT_TRACK": "1", "HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1",
    }

    def __init__(self) -> None:
        """Know a server that is not started."""
        self.process: subprocess.Popen[bytes] | None = None
        self.loaded = False
        self.folder = Path()
        self.starting = asyncio.Lock()

    @staticmethod
    def failure(message: str) -> ProviderError:
        """Return the error that says ``message``: trying again would not help."""
        return ProviderError(message, context={"provider": "vllm"}, retryable=False)

    @classmethod
    def check(cls) -> None:
        """Refuse to go on without vLLM.

        Raises:
            ProviderError: It is not among the installed packages.
        """
        if importlib.util.find_spec("vllm") is None:
            raise cls.failure(
                "Install ostro[vllm] to run models with vLLM. It runs on Linux, and on a Mac with "
                "Apple silicon under Python 3.13. On Windows, run Ostro in WSL",
            )

    @property
    def socket(self) -> Path:
        """Where it answers, while it runs."""
        return self.folder / "socket"

    @property
    def running(self) -> bool:
        """Whether its process is alive. Its model may still be loading."""
        return self.process is not None and self.process.poll() is None

    async def start(self, model: Path, options: list[str]) -> None:
        """Load the model in a folder, unless it is loaded. It returns once the model answers.

        Raises:
            ProviderError: The model needs more memory than is free, or vLLM could not load it. It
                holds the errors vLLM gave.
        """
        async with self.starting:
            if self.running:
                return
            await self.stop()
            needed = sum(path.stat().st_size for path in model.glob("*.safetensors"))
            free = (await Memory.read()).free_bytes
            if needed > free:
                raise self.failure(
                    f"The model needs {needed / 1e9:.1f} GB of memory and {free / 1e9:.1f} GB is "
                    "free. Stop another model, quit other programs, or choose a smaller one",
                )
            self.folder = Path(tempfile.mkdtemp(prefix="ostro-"))
            guard = Path(__file__).with_name("guard.py")
            with (self.folder / "log").open("wb") as log:
                self.process = subprocess.Popen(
                    [
                        sys.executable, "-I", str(guard), str(self.folder),
                        sys.executable, "-P", "-m", "vllm.entrypoints.cli.main",
                        "serve", str(model), "--uds", str(self.socket), *options,
                    ],
                    env={**os.environ, **self.env},
                    stdin=subprocess.PIPE,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            try:
                async with asyncio.timeout(self.loading_seconds):
                    while not await self.answers():
                        if not self.running:
                            raise self.failure(f"vLLM did not start: {self.told()}")
                        await asyncio.sleep(0.2)
            except TimeoutError as error:
                await self.stop()
                raise self.failure(
                    f"vLLM did not load the model within {self.loading_seconds:g} seconds",
                ) from error
            except BaseException:
                await self.stop()
                raise
            self.loaded = True

    async def answers(self) -> bool:
        """Return whether the model is loaded and answers."""
        transport = httpx2.AsyncHTTPTransport(uds=str(self.socket))
        async with httpx2.AsyncClient(transport=transport, base_url="http://vllm") as client:
            try:
                return (await client.get("/health")).status_code == 200
            except httpx2.TransportError:
                return False

    def told(self) -> str:
        """Return the errors vLLM wrote, or the last it wrote when none reads as one."""
        lines = (self.folder / "log").read_text(errors="replace").strip().splitlines()
        errors = [line for line in lines if "Error: " in line or "error: " in line]
        return "\n".join(errors[-3:] or lines[-5:])

    async def stop(self) -> None:
        """Stop it and free its memory. A reply it is writing breaks off."""
        process, self.process, self.loaded = self.process, None, False
        if process is None:
            return
        assert process.stdin is not None
        process.stdin.close()
        try:
            await asyncio.to_thread(process.wait, 20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
        await asyncio.to_thread(shutil.rmtree, self.folder, ignore_errors=True)
