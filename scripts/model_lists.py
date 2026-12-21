"""Write each provider's known models into its module, and their prices and windows to a table.

Run it with both API keys in the environment:

    ANTHROPIC_API_KEY=... OPENAI_API_KEY=... uv run scripts/model_lists.py

It rewrites the ``AnthropicModel`` and ``OpenAIModel`` declarations, so an editor offers the
current model ids as completions. OpenAI's list is what the key's account can use, filtered to
chat models. Prices and context windows, written to ``models.json``, come from OpenRouter's
public list of models, matched by name: a model OpenRouter does not list has neither.
"""

import ast
import asyncio
import json
import os
import re
from decimal import Decimal
from pathlib import Path
from typing import Any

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


async def openrouter_models(client: httpx2.AsyncClient) -> dict[str, dict[str, Any]]:
    """Return each model OpenRouter lists, as it lists it, keyed as ``plain`` keys model ids.

    Variants such as ``:batch`` are left out.
    """
    response = await client.get("https://openrouter.ai/api/v1/models")
    return {
        plain(model["id"]): model
        for model in response.raise_for_status().json()["data"]
        if ":" not in model["id"]
    }


def plain(model: str) -> str:
    """Return a model id as both lists can match it: vendor-qualified, undated, dots as dashes.

    ``anthropic/claude-opus-4.5`` and ``claude-opus-4-5-20251101`` under ``anthropic/`` both
    become ``anthropic/claude-opus-4-5``.
    """
    return re.sub(r"-\d{4}-?\d{2}-?\d{2}$", "", model).replace(".", "-")


def price(pricing: dict[str, Any]) -> dict[str, Any]:
    """Return an OpenRouter pricing, per token, as the fields of a ``Price``, per million.

    A long-prompt override becomes ``long`` and ``long_from_tokens``; other overrides are left
    out.
    """
    names = {
        "input": "prompt",
        "output": "completion",
        "cache_read": "input_cache_read",
        "cache_write": "input_cache_write",
    }
    fields: dict[str, Any] = {
        field: float(Decimal(pricing[key]).scaleb(6))
        for field, key in names.items()
        if key in pricing
    }
    longer = [entry for entry in pricing.get("overrides", []) if "min_prompt_tokens" in entry]
    if longer:
        fields["long_from_tokens"] = longer[0]["min_prompt_tokens"]
        fields["long"] = price(longer[0])
    return fields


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
    """Fetch the lists, prices and windows, and write them into the provider package."""
    providers = Path(__file__).resolve().parents[1] / "src" / "ostro" / "providers"
    async with httpx2.AsyncClient(timeout=30) as client:
        listed = {
            "anthropic": await anthropic_models(client),
            "openai": await openai_models(client),
        }
        known = await openrouter_models(client)
    declare(providers / "anthropic.py", "AnthropicModel", listed["anthropic"])
    declare(providers / "openai.py", "OpenAIModel", listed["openai"])
    table = {
        vendor: {
            model: {
                "price": price(known[plain(f"{vendor}/{model}")]["pricing"]),
                "context_window": known[plain(f"{vendor}/{model}")]["context_length"],
            }
            for model in sorted(set(models))
            if plain(f"{vendor}/{model}") in known
        }
        for vendor, models in listed.items()
    }
    (providers / "models.json").write_text(json.dumps(table, indent=2) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
