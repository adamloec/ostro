from functools import partial

import pytest

from ostro.kernel import PluginState, Signal
from ostro.lib.exceptions import ContextDisposedError, ServiceConflictError, ServiceUnavailableError
from tests.kernel.plugins import (
    Asked,
    Greeter,
    GreeterPlugin,
    Polite,
    Priced,
    Shouted,
    Whispered,
)


async def price(event: Priced) -> int:
    return event.amount


async def add_ten(event: Priced, proceed) -> int:
    return await proceed(event) + 10


async def double(event: Priced, proceed) -> int:
    return 2 * await proceed(event)


async def discount(event: Priced, proceed) -> int:
    return await proceed(Priced(amount=event.amount - 1))


async def silent(query: Asked) -> str | None:
    return None


async def expert(query: Asked) -> str | None:
    return f"all about {query.topic}"


async def latecomer(query: Asked) -> str | None:
    return "too late"


async def broken(signal: Shouted) -> None:
    raise RuntimeError("listener broke")


async def test_every_listener_hears_a_signal_in_registration_order(kernel, journal):
    kernel.root.on(Shouted, partial(journal.note, "first"))
    kernel.root.on(Shouted, partial(journal.note, "second"))

    await kernel.root.emit(Shouted(word="hey"))

    assert journal.entries == ["first: Shouted(word='hey')", "second: Shouted(word='hey')"]


async def test_a_listener_on_a_base_signal_hears_its_subclasses(kernel, journal):
    kernel.root.on(Signal, partial(journal.note, "all"))

    await kernel.root.emit(Whispered(word="psst"))

    assert journal.entries == ["all: Whispered(word='psst')"]


async def test_a_failing_listener_does_not_stop_the_others(kernel, journal):
    kernel.root.on(Shouted, broken)
    kernel.root.on(Shouted, partial(journal.note, "after"))

    with pytest.raises(ExceptionGroup) as raised:
        await kernel.root.emit(Shouted(word="hey"))

    assert raised.group_contains(RuntimeError, match="listener broke")
    assert journal.entries == ["after: Shouted(word='hey')"]


async def test_wrappers_run_outermost_first_around_the_core(kernel):
    kernel.root.on(Priced, add_ten)
    kernel.root.on(Priced, double)

    assert await kernel.root.call(Priced(amount=1), price) == 12


async def test_a_wrapper_can_change_the_event_the_core_sees(kernel):
    kernel.root.on(Priced, discount)

    assert await kernel.root.call(Priced(amount=5), price) == 4


async def test_a_call_with_no_wrappers_runs_the_core(kernel):
    assert await kernel.root.call(Priced(amount=5), price) == 5


async def test_the_first_answer_that_is_not_none_wins(kernel):
    kernel.root.on(Asked, silent)
    kernel.root.on(Asked, expert)
    kernel.root.on(Asked, latecomer)

    assert await kernel.root.ask(Asked(topic="kernels")) == "all about kernels"


async def test_a_query_no_one_answers_comes_back_none(kernel):
    kernel.root.on(Asked, silent)

    assert await kernel.root.ask(Asked(topic="kernels")) is None


async def test_a_handler_removed_early_stops_hearing(kernel, journal):
    remove = kernel.root.on(Shouted, partial(journal.note, "early"))

    await remove()
    await remove()
    await kernel.root.emit(Shouted(word="hey"))

    assert journal.entries == []


async def test_asking_for_a_service_nothing_provides_is_refused(kernel):
    with pytest.raises(ServiceUnavailableError, match="Nothing provides Greeter"):
        kernel.root.get(Greeter)


async def test_a_disposed_context_refuses_new_registrations(kernel):
    run = kernel.root.scope()
    await run.dispose()

    with pytest.raises(ContextDisposedError):
        run.provide(Greeter, Polite("Hi"))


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


async def test_a_run_keeps_the_plugins_it_opened_with_until_it_ends(kernel, journal):
    greeter = await kernel.load(GreeterPlugin())

    async with kernel.root.scope() as run:
        await kernel.unload(greeter)

        assert greeter.state is PluginState.UNLOADED
        assert run.get(Greeter).greet("Ada") == "Hello, Ada"
        assert "greeter disposed" not in journal.entries
        with pytest.raises(ServiceUnavailableError):
            kernel.root.get(Greeter)

    assert journal.entries[-1] == "greeter disposed"
