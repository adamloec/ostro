import pytest

from ostro.kernel import Kernel


@pytest.fixture
async def kernel():
    async with Kernel() as kernel:
        yield kernel
