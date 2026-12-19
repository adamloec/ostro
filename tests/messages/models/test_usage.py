from ostro.messages import (
    Usage,
)


def test_usage_adds_field_by_field():
    total = Usage(input_tokens=10, output_tokens=2) + Usage(input_tokens=5, cache_write_tokens=7)

    assert total == Usage(input_tokens=15, output_tokens=2, cache_write_tokens=7)
