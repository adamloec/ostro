"""Hugging Face, where open models are: finding them and downloading them, with its own library."""

import asyncio
import os
import sys
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import ClassVar

import httpx2
from huggingface_hub import CacheNotFound, constants, scan_cache_dir, snapshot_download
from huggingface_hub.errors import (
    DryRunError,
    HFValidationError,
    LocalEntryNotFoundError,
)
from huggingface_hub.file_download import repo_folder_name

from ostro.providers.vllm.models import OpenModel, Progress
from ostro.providers.vllm.server import Memory, VLLMServer


class HuggingFace:
    """The models on Hugging Face, and in its cache on this machine, which other programs share.

    Attributes:
        room: What a model takes in memory for each byte of its files, its working memory for one
            short conversation included.
        left_out: The files not downloaded: copies of the weights in formats that can run code.
        env: What a download is run with: plainly, which shows how far it is.
    """

    room: ClassVar[float] = 1.2
    left_out: ClassVar[list[str]] = ["*.bin", "*.pt", "*.pth", "*.pkl", "*.ckpt"]
    env: ClassVar[dict[str, str]] = {"HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DISABLE_XET": "1"}

    @classmethod
    async def search(cls, text: str, limit: int) -> list[OpenModel]:
        """Return the chat models that match ``text``, the most downloaded first.

        On a Mac, those are models converted for it. Models whose size is not known are left out.

        Raises:
            ProviderError: Hugging Face could not be reached or refused, or there is no GPU.
        """
        kept = "mlx" if sys.platform == "darwin" else "safetensors"
        query = {
            "search": text, "filter": [kept, "conversational"], "sort": "downloads",
            "limit": limit, "expand": ["cardData", "downloads", "gated", "safetensors"],
        }
        memory = await Memory.read()
        try:
            async with httpx2.AsyncClient(base_url=constants.ENDPOINT, timeout=30) as client:
                answer = (await client.get("/api/models", params=query)).raise_for_status()
        except httpx2.HTTPError as error:
            raise VLLMServer.failure(f"Hugging Face: {error}") from error
        found = []
        for row in answer.json():
            size = (row.get("safetensors") or {}).get("totalFileSize")
            if size:
                named = (row.get("cardData") or {}).get("license")
                found.append(OpenModel(
                    id=row["id"],
                    size_bytes=size,
                    license=named if isinstance(named, str) else None,
                    downloads=row.get("downloads") or 0,
                    gated=bool(row.get("gated")),
                    fits=size * cls.room <= memory.total_bytes,
                ))
        return found

    @classmethod
    def folder(cls, model: str) -> Path | None:
        """Return where a model is on this machine, or None unless it is there whole."""
        given = Path(model).expanduser()
        if given.is_dir():
            return given
        try:
            kept = snapshot_download(model, local_files_only=True, ignore_patterns=cls.left_out)
        except (LocalEntryNotFoundError, HFValidationError):
            return None
        return Path(kept)

    @classmethod
    def kept(cls) -> dict[str, Path]:
        """Return where each model that is on this machine whole is, by its name."""
        try:
            repos = scan_cache_dir(constants.HF_HUB_CACHE).repos
        except CacheNotFound:
            return {}
        names = sorted(repo.repo_id for repo in repos if repo.repo_type == "model")
        return {name: folder for name in names if (folder := cls.folder(name)) is not None}

    @classmethod
    async def download(cls, model: str) -> AsyncGenerator[Progress]:
        """Download a model, and yield how far it is. One that was broken off goes on.

        It is Hugging Face's own command, run beside this process so that closing this stops it.

        Raises:
            ProviderError: The model is not there, needs its owner's leave, or did not arrive.
        """
        try:
            files = await asyncio.to_thread(
                snapshot_download, model, ignore_patterns=cls.left_out, dry_run=True,
            )
        except (OSError, HFValidationError) as error:
            reason = error.__cause__ if isinstance(error, DryRunError) else error
            raise VLLMServer.failure(f"Hugging Face: {reason}") from error
        total = sum(file.file_size or 0 for file in files)
        kept = Path(constants.HF_HUB_CACHE, repo_folder_name(repo_id=model, repo_type="model"))
        command = [sys.executable, "-P", "-m", "huggingface_hub.cli.hf", "download", model]
        for pattern in cls.left_out:
            command += ["--exclude", pattern]
        process = await asyncio.create_subprocess_exec(
            *command,
            env={**os.environ, **cls.env},
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        ending = asyncio.create_task(process.communicate())
        try:
            while not ending.done():
                done = await asyncio.to_thread(cls.arrived, kept / "blobs")
                yield Progress(done_bytes=min(done, total), total_bytes=total)
                await asyncio.wait([ending], timeout=0.5)
        finally:
            if process.returncode is None:
                process.kill()
            _, told = await ending
        if process.returncode:
            said = told.decode(errors="replace").strip()[-2000:]
            raise VLLMServer.failure(f"{model} did not arrive: {said}")
        yield Progress(done_bytes=total, total_bytes=total)

    @staticmethod
    def arrived(folder: Path) -> int:
        """Return the size of the files in ``folder``, half-downloaded ones included."""
        sizes = 0
        for path in folder.glob("*"):
            try:
                sizes += path.stat().st_blocks * 512
            except FileNotFoundError:
                continue
        return sizes
