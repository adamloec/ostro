import pytest
from pydantic import ValidationError

from ostro.messages import (
    File,
)


def test_a_file_needs_exactly_one_of_data_or_url():
    with pytest.raises(ValidationError, match="exactly one of data or url"):
        File(media_type="image/png")
    with pytest.raises(ValidationError, match="exactly one of data or url"):
        File(media_type="image/png", data=b"x", url="https://example.com/x.png")
