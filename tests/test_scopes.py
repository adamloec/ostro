from functools import partial

import pytest

from ostro.lib.exceptions import (
    ContextDisposedError,
    ServiceConflictError,
    ServiceUnavailableError,
)
from tests.plugins import Greeter, Polite, Shouted


async def test_a_scope_hears_only_its_own_signals(kernel, journal):
    async with kernel.root.scope() as first, kernel.root.scope() as second:
        first.on(Shouted, partial(journal.note, "first"))
        second.on(Shouted, partial(journal.note, "second"))

        await first.emit(Shouted(word="hey"))

    assert journal.entries == ["first: Shouted(word='hey')"]


async def test_kernel_wide_listeners_hear_every_scope(kernel, journal):
    kernel.root.on(Shouted, partial(journal.note, "host"))

    async with kernel.root.scope() as run:
        await run.emit(Shouted(word="hey"))

    assert journal.entries == ["host: Shouted(word='hey')"]


async def test_a_nested_scope_hears_the_listeners_of_the_scopes_above(kernel, journal):
    async with kernel.root.scope() as run:
        run.on(Shouted, partial(journal.note, "run"))
        async with run.scope() as step:
            await step.emit(Shouted(word="hey"))

    assert journal.entries == ["run: Shouted(word='hey')"]


async def test_a_nested_scope_sees_the_services_of_the_scopes_above(kernel):
    async with kernel.root.scope() as run:
        run.provide(Greeter, Polite("Hi"))
        async with run.scope() as step:
            assert step.get(Greeter).greet("Ada") == "Hi, Ada"


async def test_disposing_a_scope_undoes_what_it_registered(kernel, journal):
    async with kernel.root.scope() as run:
        run.provide(Greeter, Polite("Hi"))
        run.effect(partial(journal.record, "run ended"))
        step = run.scope()

    assert journal.entries == ["run ended"]
    with pytest.raises(ServiceUnavailableError):
        run.get(Greeter)
    with pytest.raises(ContextDisposedError):
        step.scope()


async def test_a_scope_service_stays_out_of_the_kernel(kernel):
    async with kernel.root.scope() as run:
        run.provide(Greeter, Polite("Hi"))

        with pytest.raises(ServiceUnavailableError):
            kernel.root.get(Greeter)
        with pytest.raises(ServiceConflictError):
            run.provide(Greeter, Polite("Hey"))
