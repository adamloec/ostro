import pytest

from tests.core.kernel.plugins import Journal


@pytest.fixture
def journal(kernel):
    journal = Journal()
    kernel.root.provide(Journal, journal)
    return journal
