"""run_cycle serializes live cycles with the CycleLock; dry runs never take it."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from hedge_fund.domain.cycle import CycleOptions, CycleOutcome, CycleReport
from hedge_fund.ports.lock import CycleLockedError
from hedge_fund.services.cycle import run_cycle
from tests.cycle_world import AS_OF, EVENING, TODAY, Clock, World


class FakeLock:
    """CycleLock counting acquisitions; ``held`` makes ``hold`` refuse."""

    def __init__(self, *, held: bool = False) -> None:
        self.held = held
        self.entered = 0
        self.active = False

    @contextmanager
    def hold(self) -> Iterator[None]:
        if self.held:
            raise CycleLockedError("held")
        self.entered += 1
        self.active = True
        try:
            yield
        finally:
            self.active = False


def _watch_saves(world: World, lock: FakeLock) -> list[bool]:
    """Record ``lock.active`` at every report save, i.e. whether cycle work ran under the lock."""
    seen: list[bool] = []
    store = world.report_store
    original = store.save

    def save(report: CycleReport) -> None:
        seen.append(lock.active)
        original(report)

    store.save = save  # type: ignore[method-assign]
    return seen


def _run(world: World, lock: FakeLock, *, dry_run: bool = False):  # noqa: ANN202
    deps = dataclasses.replace(world.deps, cycle_lock=lock)
    return run_cycle(
        deps,
        as_of=AS_OF,
        today=TODAY,
        options=CycleOptions(dry_run=dry_run),
        now=Clock(EVENING),
    )


def test_held_lock_refuses_the_live_cycle_and_submits_nothing() -> None:
    world = World()
    with pytest.raises(CycleLockedError):
        _run(world, FakeLock(held=True))
    assert world.broker.submitted == []
    assert world.gate.summaries == []
    assert world.report_store.saved == []


def test_lock_is_held_for_the_whole_live_cycle_and_released_after() -> None:
    world = World()
    lock = FakeLock()
    saves = _watch_saves(world, lock)
    report = _run(world, lock)
    assert report.outcome is not CycleOutcome.DRY_RUN
    assert lock.entered == 1
    assert saves == [True]
    assert lock.active is False


def test_lock_is_released_when_the_cycle_raises() -> None:
    world = World()
    lock = FakeLock()
    saves = _watch_saves(world, lock)
    world.prices = None  # type: ignore[assignment]
    with pytest.raises(Exception):  # noqa: B017, PT011
        _run(world, lock)
    assert lock.entered == 1
    assert saves == [True]
    assert lock.active is False


def test_dry_run_ignores_the_lock() -> None:
    world = World()
    lock = FakeLock(held=True)
    report = _run(world, lock, dry_run=True)
    assert report.outcome is CycleOutcome.DRY_RUN
    assert lock.entered == 0
