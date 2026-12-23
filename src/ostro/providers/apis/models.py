"""The model table: the price and context window of each provider's known models."""

from importlib.resources import files

from pydantic import TypeAdapter

from ostro.core.provider import ModelInfo


class ModelTable:
    """What ``models.json`` lists. ``scripts/model_lists.py`` writes it from OpenRouter's list."""

    @staticmethod
    def of(provider: str) -> dict[str, ModelInfo]:
        """Return what the table lists for each of ``provider``'s models, by id."""
        listed = files("ostro.providers.apis").joinpath("models.json").read_text()
        return TypeAdapter(dict[str, dict[str, ModelInfo]]).validate_json(listed).get(provider, {})
