import pytest

from tests.kernel.plugins import Journal


@pytest.fixture
def journal(kernel):
    journal = Journal()
    kernel.root.provide(Journal, journal)
    return journal
