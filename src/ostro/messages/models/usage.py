"""Usage: the tokens one model reply used."""

from pydantic import BaseModel, Field


class Usage(BaseModel):
    """Tokens one model reply used."""

    input_tokens: int = Field(default=0, description="Prompt tokens read at the full rate.")
    output_tokens: int = Field(default=0, description="Tokens written, thinking included.")
    cache_read_tokens: int = Field(default=0, description="Prompt tokens read from the cache.")
    cache_write_tokens: int = Field(default=0, description="Prompt tokens written to the cache.")

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
        )
