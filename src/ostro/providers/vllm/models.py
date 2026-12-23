"""What is known of an open model before it runs, and of its download."""

from pydantic import BaseModel, Field


class Progress(BaseModel):
    """How far a download is."""

    done_bytes: int = Field(description="What has arrived.")
    total_bytes: int = Field(description="What there is to download.")


class OpenModel(BaseModel):
    """A model on Hugging Face."""

    id: str = Field(description="Its name on Hugging Face, which ``VLLM`` takes as its model.")
    size_bytes: int = Field(description="The size of its files.")
    license: str | None = Field(default=None, description="Its license, as its page names it.")
    downloads: int = Field(default=0, description="How often it was downloaded in a month.")
    gated: bool = Field(
        default=False,
        description="Whether its owner has to let you have it first, on its page.",
    )
    fits: bool = Field(description="Whether this machine has the memory for it.")
