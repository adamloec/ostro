import pytest

from ostro.kernel import Kernel
from tests.kernel.plugins import Journal


@pytest.fixture
async def kernel():
    async with Kernel() as kernel:
        yield kernel


@pytest.fixture
def journal(kernel):
    journal = Journal()
    kernel.root.provide(Journal, journal)
    return journal
