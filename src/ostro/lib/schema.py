"""The JSON schema a model is shown: names, types and descriptions, and no titles.

A title repeats the name its property or definition already has. Leaving it out costs fewer
tokens, and with the schema closed, the reply's first byte comes back sooner. A type's schema is
written once and kept, since writing one is far slower than everything else a run does with it.
"""

import json
from functools import lru_cache
from typing import Any

from pydantic import TypeAdapter
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaMode, JsonSchemaValue
from pydantic_core import CoreSchema


class PromptSchema(GenerateJsonSchema):
    """Writes JSON schemas for prompts, keeping only the titles that were set by hand."""

    def field_title_should_be_set(self, schema: object) -> bool:
        """Set no title that a field's name would make."""
        return False

    def generate(self, schema: CoreSchema, mode: JsonSchemaMode = "validation") -> JsonSchemaValue:
        """Write the schema, without the titles of the model and of each model it defines."""
        generated = super().generate(schema, mode)
        for node in [generated, *generated.get("$defs", {}).values()]:
            node.pop("title", None)
        return generated

    @staticmethod
    @lru_cache(maxsize=1024)
    def text(kind: Any) -> str:
        """Return the prompt schema of ``kind`` as JSON text, written the first time it is asked.

        The 1,024 types asked for most recently are kept.
        """
        return json.dumps(TypeAdapter(kind).json_schema(schema_generator=PromptSchema))

    @staticmethod
    def of(kind: Any) -> dict[str, Any]:
        """Return the prompt schema of ``kind``: a copy of the kept one, the caller's to change."""
        return json.loads(PromptSchema.text(kind))
