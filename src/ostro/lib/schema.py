"""The JSON schemas a model is shown, and the check of an answer against one.

The schema of a type holds names, types and descriptions, and no titles.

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


class AnswerSchema:
    """A JSON schema an application was given, such as one its user wrote, for answers to fit.

    ``jsonschema`` loads when one is first used, so importing Ostro does not wait for it.
    """

    @staticmethod
    def check(schema: dict[str, Any]) -> None:
        """Refuse a schema that is not one.

        Raises:
            ValueError: It breaks the rules of JSON Schema.
        """
        from jsonschema import Draft202012Validator, SchemaError
        from jsonschema.validators import validator_for

        try:
            validator_for(schema, Draft202012Validator).check_schema(schema)
        except SchemaError as error:
            raise ValueError(f"Not a JSON schema: {error.json_path}: {error.message}") from error

    @staticmethod
    def read(text: str, schema: dict[str, Any]) -> Any:
        """Return the JSON ``text`` holds, when it fits ``schema``.

        A reference the schema makes to another document is not followed.

        Raises:
            ValueError: The text is not JSON, or does not fit: one line says each reason.
        """
        from jsonschema import Draft202012Validator
        from jsonschema.validators import validator_for
        from referencing import Registry

        answer = json.loads(text)
        checker = validator_for(schema, Draft202012Validator)(schema, registry=Registry())
        reasons = [f"{error.json_path}: {error.message}" for error in checker.iter_errors(answer)]
        if reasons:
            raise ValueError("\n".join(reasons))
        return answer
