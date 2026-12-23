"""``VLLM``, against stand-ins for vLLM and for Hugging Face."""

import asyncio
import hashlib
import json
import os
import signal
import subprocess
import sys
from contextlib import aclosing
from pathlib import Path

import pytest

from ostro import Agent, Message, Role, Text
from ostro.lib.exceptions import ProviderError
from ostro.providers import VLLM, ListedModel, OpenModel, Prompt, Settings, ToolSpec
from ostro.providers.vllm.server import Memory, VLLMServer

FILES = {"model.safetensors": 900, "config.json": 100, "model.bin": 5000}
COMMIT = "a" * 40
LISTED = {
    "id": "org/small", "downloads": 7, "gated": "manual", "cardData": {"license": "mit"},
    "safetensors": {"totalFileSize": 1000},
}


@pytest.fixture(autouse=True)
async def vllm(monkeypatch):
    """The stand-in in vLLM's place, for this process and those it starts."""
    folder = str(Path(__file__).with_name("standin"))
    monkeypatch.syspath_prepend(folder)
    monkeypatch.setenv("PYTHONPATH", folder)
    yield
    for server in VLLMServer.servers.values():
        await server.stop()
    VLLMServer.servers.clear()


@pytest.fixture(autouse=True)
def memory(monkeypatch):
    """A machine with room for 2000 bytes, all of them free."""
    held = Memory(total_bytes=2000, free_bytes=2000)

    async def read():
        return held

    monkeypatch.setattr(Memory, "read", read)
    return held


@pytest.fixture
def folder(tmp_path) -> Path:
    """A model's folder."""
    made = tmp_path / "a model"
    made.mkdir()
    return made


@pytest.fixture
async def hub(monkeypatch, tmp_path):
    """Hugging Face, with one model, and an empty cache: what it was asked, in order."""
    asked: list[str] = []

    async def serve(reader, writer):
        head = (await reader.readuntil(b"\r\n\r\n")).decode()
        method, path, _ = head.split(maxsplit=2)
        asked.append(f"{method} {path}")
        status, sent, headers = "200 OK", b"", {"x-repo-commit": COMMIT}
        name = path.rpartition("/")[2]
        if "missing" in path:
            status, headers = "404 Not Found", {"x-error-code": "RepoNotFound"}
        elif "/resolve/" in path:
            sent = b"x" * FILES[name]
            headers |= {"etag": f'"{hashlib.sha256(sent).hexdigest()}"'}
        elif "/tree/" in path:
            sent = json.dumps([
                {"type": "file", "path": file, "size": size, "oid": file}
                for file, size in FILES.items()
            ]).encode()
        elif "?" in path and "/api/models?" in path:
            sent = json.dumps([LISTED, {"id": "org/unknown"}]).encode()
        else:
            files = [{"rfilename": file} for file in FILES]
            sent = json.dumps({"id": "org/small", "sha": COMMIT, "siblings": files}).encode()
        headers |= {"content-length": str(len(sent)), "connection": "close"}
        lines = "".join(f"{key}: {value}\r\n" for key, value in headers.items())
        writer.write(f"HTTP/1.1 {status}\r\n{lines}\r\n".encode())
        if method != "HEAD":
            if name == "model.safetensors":
                writer.write(sent[:450])
                await writer.drain()
                await asyncio.sleep(1)
                sent = sent[450:]
            writer.write(sent)
        await writer.drain()
        writer.close()

    async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
        address = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        cache = str(tmp_path / "cache")
        monkeypatch.setenv("HF_ENDPOINT", address)
        monkeypatch.setenv("HF_HUB_CACHE", cache)
        monkeypatch.setattr("huggingface_hub.constants.ENDPOINT", address)
        monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", cache)
        monkeypatch.setattr(
            "huggingface_hub.constants.HUGGINGFACE_CO_URL_TEMPLATE",
            address + "/{repo_id}/resolve/{revision}/{filename}",
        )
        yield asked


def loads(folder: Path) -> list[int]:
    """Return the process of each time the model in ``folder`` was loaded."""
    return [int(line) for line in (folder / "loads").read_text().split()]


def alive(process: int) -> bool:
    try:
        os.kill(process, 0)
    except ProcessLookupError:
        return False
    return True


async def gone(process: int) -> None:
    async with asyncio.timeout(10):
        while alive(process):
            await asyncio.sleep(0.05)


async def test_the_first_reply_loads_the_model_and_its_settings_reach_it(folder):
    provider = VLLM(model=str(folder), top_k=20, min_p=0.1, seed=3, thinking=False)
    assert not provider.loaded

    run = await Agent(provider=provider, settings=Settings(temperature=0.5)).run("Hi")

    assert run.text == "Hello." and provider.loaded
    assert (run.usage.input_tokens, run.usage.cache_read_tokens, run.usage.cost_usd) == (5, 4, 0)
    asked = json.loads((folder / "asked").read_text())
    assert (asked["top_k"], asked["min_p"], asked["seed"]) == (20, 0.1, 3)
    assert asked["temperature"] == 0.5
    assert asked["chat_template_kwargs"] == {"enable_thinking": False}
    assert "repetition_penalty" not in asked


async def test_agents_share_a_model_until_it_is_stopped(folder):
    agents = [
        Agent(provider=VLLM(model=str(folder), seed=seed)) for seed in range(3)
    ]
    await asyncio.gather(*(agent.run("Hi") for agent in agents))
    [process] = loads(folder)

    await agents[0].provider.stop()

    assert not agents[1].provider.loaded and not alive(process)
    assert (await agents[1].run("Hi")).text == "Hello." and len(loads(folder)) == 2


async def test_another_way_to_load_a_model_loads_it_again(folder):
    for window in (1000, 2000):
        await VLLM(model=str(folder), context_window=window).start()
    assert len(loads(folder)) == 2


async def test_only_this_user_can_reach_the_model(folder):
    provider = VLLM(model=str(folder))
    await provider.start()
    assert provider.server.folder.stat().st_mode & 0o077 == 0


async def test_a_model_that_crashed_is_loaded_again(folder):
    provider = VLLM(model=str(folder), retries=0)
    agent = Agent(provider=provider)
    with pytest.raises(ProviderError):
        await agent.run("CRASH NOW")
    async with asyncio.timeout(10):
        while provider.loaded:
            await asyncio.sleep(0.05)

    assert (await agent.run("Hi")).text == "Hello."


async def test_a_model_that_does_not_load_says_why_and_leaves_nothing(folder):
    (folder / "broken").touch()
    provider = VLLM(model=str(folder))

    with pytest.raises(ProviderError, match="ValueError: the model is too large$") as failed:
        await provider.start()

    assert not failed.value.retryable and not provider.server.folder.exists()


async def test_the_model_ends_with_the_process_that_loaded_it_however_that_ends(folder):
    code = (
        "import asyncio, sys; from ostro.providers import VLLM\n"
        "from ostro.providers.vllm.server import Memory\n"
        "async def read(): return Memory(total_bytes=2000, free_bytes=2000)\n"
        "Memory.read = read\n"
        "async def main():\n"
        "    provider = VLLM(model=sys.argv[1])\n"
        "    await provider.start()\n"
        "    print(provider.server.folder, flush=True); await asyncio.sleep(60)\n"
        "asyncio.run(main())"
    )
    holder = await asyncio.create_subprocess_exec(
        sys.executable, "-c", code, str(folder), stdout=subprocess.PIPE,
    )
    temporary = Path((await holder.stdout.readline()).decode().strip())
    assert temporary.is_dir()
    [process] = loads(folder)

    holder.send_signal(signal.SIGKILL)
    await holder.wait()

    await gone(process)
    async with asyncio.timeout(10):
        while temporary.exists():
            await asyncio.sleep(0.05)


async def test_a_model_larger_than_the_free_memory_is_not_loaded(folder, memory):
    (folder / "model.safetensors").write_bytes(b"x" * 900)
    memory.free_bytes = 800

    with pytest.raises(ProviderError, match="is free. Stop another model"):
        await VLLM(model=str(folder)).start()

    assert not (folder / "loads").exists()


async def test_a_search_says_what_a_model_takes_and_whether_it_fits(hub, memory):
    [found] = await VLLM.search("small", 5)
    assert found == OpenModel(
        id="org/small", size_bytes=1000, license="mit", downloads=7, gated=True, fits=True,
    )
    assert "search=small" in hub[0] and "limit=5" in hub[0]

    memory.total_bytes = 1100
    assert not (await VLLM.search("small"))[0].fits


async def test_a_download_says_how_far_it_is_and_happens_once(hub):
    provider = VLLM(model="org/small")
    assert not provider.downloaded

    steps = [step async for step in provider.download()]

    assert steps[0].done_bytes < 1000 and {step.total_bytes for step in steps} == {1000}
    assert steps[-1].done_bytes == 1000 and provider.downloaded
    assert not any("model.bin" in ask for ask in hub)
    asked = len(hub)
    assert [step async for step in provider.download()] == [] and len(hub) == asked


async def test_a_download_broken_off_is_not_taken_as_whole_and_goes_on_when_asked(hub):
    provider = VLLM(model="org/small")
    async with aclosing(provider.download()) as progress:
        async for _ in progress:
            if any(ask.startswith("GET") and "model.safetensors" in ask for ask in hub):
                break
    assert not provider.downloaded

    assert (await Agent(provider=provider).run("Hi")).text == "Hello."


async def test_it_lists_the_chat_models_that_are_here_whole(hub, tmp_path):
    provider = VLLM(model="org/small")
    assert await provider.list_models() == []

    async with aclosing(provider.download()) as progress:
        async for _ in progress:
            pass
    assert await provider.list_models() == []

    (provider.hub().folder("org/small") / "chat_template.jinja").write_text("{{ messages }}")
    assert await provider.list_models() == [ListedModel(id="org/small", name="small")]


async def test_a_model_that_is_not_there_is_refused(hub):
    for model in ("org/missing", "/no/such/folder"):
        with pytest.raises(ProviderError, match="Hugging Face: ") as failed:
            await VLLM(model=model).start()
        assert not failed.value.retryable


@pytest.mark.parametrize(
    ("template", "tools", "thinking"),
    [
        ("<tool_call>\n<function=x> <think>", "qwen3_coder", "qwen3"),
        ("<tool_call>{} <think>", "hermes", "qwen3"),
        ("<tool_call>x<arg_key> <think>", "glm47", "glm45"),
        ("<|tool_call> <|channel>", "gemma4", "gemma4"),
        ("<|channel|>", "openai", "openai_gptoss"),
        ("[TOOL_CALLS]", "mistral", None),
        ("plain", None, None),
    ],
)
def test_a_models_template_says_how_it_calls_tools_and_thinks(
    folder, template, tools, thinking,
):
    (folder / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
    provider = VLLM(model=str(folder))
    assert provider.parser("tool", folder) == tools
    assert provider.parser("reasoning", folder) == thinking
    assert ("--enable-auto-tool-choice" in provider.command(folder)) == (tools is not None)


def test_settings_and_options_reach_the_command(folder):
    command = VLLM(
        model=str(folder), context_window=None, parallel=4, memory=0.5, tool_parser="mine",
        options=["--dtype", "float16"],
    ).command(folder)
    text = " ".join(command)
    assert "--max-model-len" not in text and "--max-num-seqs 4" in text
    assert "--gpu-memory-utilization 0.5" in text and "--tool-call-parser mine" in text
    assert command[-2:] == ["--dtype", "float16"]


@pytest.mark.parametrize(
    "briefing", [[], [Message(role=Role.SYSTEM, parts=[Text(text="Be kind.")])]],
)
def test_a_model_is_told_the_schema_and_held_to_it_only_when_it_has_no_tools_to_call(briefing):
    asking = Message(role=Role.USER, parts=[Text(text="Hi")])
    prompt = Prompt(
        messages=[*briefing, asking], tools=[ToolSpec(name="look", description="Look.")],
        output={"title": "Report"},
    )
    provider = VLLM(model="org/small")

    free = provider.body(prompt)
    last = provider.body(prompt.model_copy(update={"use_tools": False}))

    assert "response_format" not in free and "response_format" in last
    system, user = free["messages"]
    assert system["role"] == "system" and user["content"] == "Hi"
    assert '{"title": "Report"}' in system["content"]
    assert system["content"].startswith("Be kind.") == bool(briefing)


async def test_without_the_extra_it_says_what_to_install(monkeypatch, folder):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    with pytest.raises(ProviderError, match=r"Install ostro\[vllm\]"):
        await VLLM(model=str(folder)).start()
