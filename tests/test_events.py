from functools import partial

import pytest

from ostro.kernel import Signal
from tests.plugins import Asked, Priced, Shouted, Whispered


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
