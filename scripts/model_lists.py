"""Write each provider's known models into its module, from the provider's own model list.

Run it with both API keys in the environment:

    ANTHROPIC_API_KEY=... OPENAI_API_KEY=... uv run scripts/model_lists.py

It rewrites the ``AnthropicModel`` and ``OpenAIModel`` declarations, so an editor offers the
current model ids as completions. OpenAI's list is what the key's account can use, filtered to
chat models.
"""

import ast
import asyncio
import os
import re
from pathlib import Path

import httpx2

from ostro.providers import Anthropic


async def anthropic_models(client: httpx2.AsyncClient) -> list[str]:
    """Return every model id the Anthropic API lists."""
    headers = {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": Anthropic.version}
    response = await client.get(
        "https://api.anthropic.com/v1/models", params={"limit": 1000}, headers=headers,
    )
    return [model["id"] for model in response.raise_for_status().json()["data"]]


async def openai_models(client: httpx2.AsyncClient) -> list[str]:
    """Return the chat model ids the OpenAI API lists for the key's account.

    Those are the GPT, o-series and ChatGPT models, less the audio, image, realtime, live,
    transcription, speech and search ones, which Chat Completions does not serve.
    """
    headers = {"authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
    response = await client.get("https://api.openai.com/v1/models", headers=headers)
    names = [model["id"] for model in response.raise_for_status().json()["data"]]
    chat = re.compile(r"gpt-|chatgpt-|chat-latest|o\d")
    other = re.compile(r"audio|image|realtime|live|transcribe|tts|search")
    return [name for name in names if chat.match(name) and not other.search(name)]


def declare(path: Path, alias: str, models: list[str]) -> None:
    """Rewrite the ``type <alias> = Literal[...]`` declaration in ``path`` to list ``models``."""
    source = path.read_text()
    found = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.TypeAlias) and node.name.id == alias
    )
    lines = source.splitlines(keepends=True)
    listed = "".join(f'    "{model}",\n' for model in sorted(set(models)))
    declaration = f"type {alias} = Literal[\n{listed}]\n"
    after = lines[found.end_lineno or found.lineno :]
    path.write_text("".join(lines[: found.lineno - 1]) + declaration + "".join(after))


async def main() -> None:
    """Fetch both lists and write them into the provider modules."""
    providers = Path(__file__).resolve().parents[1] / "src" / "ostro" / "providers"
    async with httpx2.AsyncClient(timeout=30) as client:
        declare(providers / "anthropic.py", "AnthropicModel", await anthropic_models(client))
        declare(providers / "openai.py", "OpenAIModel", await openai_models(client))


if __name__ == "__main__":
    asyncio.run(main())
