"""Prompt schemas: no titles, written once per type, and every caller gets its own copy."""

from pydantic import BaseModel, Field

from ostro.lib.schema import PromptSchema


class Place(BaseModel):
    """A place."""

    city: str = Field(description="The city.")


class Trip(BaseModel):
    """A trip."""

    to: Place
    nights: int


def test_a_schema_has_no_titles_but_keeps_its_descriptions():
    schema = PromptSchema.of(Trip)

    assert "title" not in schema and "title" not in schema["$defs"]["Place"]
    assert schema["$defs"]["Place"]["properties"]["city"] == {
        "description": "The city.",
        "type": "string",
    }


def test_each_caller_gets_its_own_copy_of_the_kept_schema():
    first = PromptSchema.of(Trip)
    first["properties"]["nights"]["minimum"] = 1

    assert "minimum" not in PromptSchema.of(Trip)["properties"]["nights"]
    assert PromptSchema.text(Trip) is PromptSchema.text(Trip)
