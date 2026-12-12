"""since_reset: the snapshots a breaker replay starts from after a human reset."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

from hedge_fund.domain.account import AccountSnapshot
from hedge_fund.domain.risk import LatchStatus
from hedge_fund.engine.account.history import latch_points, since_reset
from hedge_fund.engine.risk.breakers import drawdown_latch

AS_OF = date(2026, 10, 23)


def _snap(offset: int, equity: float) -> AccountSnapshot:
    day = AS_OF + timedelta(days=offset)
    return AccountSnapshot(
        as_of=day,
        observed_at=datetime(day.year, day.month, day.day, 13, tzinfo=UTC),
        equity=equity,
        holdings=(),
    )


SNAPSHOTS = (_snap(-3, 100.0), _snap(-2, 70.0), _snap(-1, 100.0), _snap(0, 99.0))


def test_without_a_reset_every_snapshot_is_kept() -> None:
    assert since_reset(SNAPSHOTS, None, as_of=AS_OF) == SNAPSHOTS


def test_a_reset_drops_the_snapshots_dated_before_it() -> None:
    kept = since_reset(SNAPSHOTS, AS_OF - timedelta(days=1), as_of=AS_OF)
    assert kept == SNAPSHOTS[2:]


def test_a_reset_dated_after_as_of_is_not_in_force_yet() -> None:
    assert since_reset(SNAPSHOTS, AS_OF + timedelta(days=1), as_of=AS_OF) == SNAPSHOTS


def test_a_reset_on_as_of_keeps_that_day_alone() -> None:
    assert since_reset(SNAPSHOTS, AS_OF, as_of=AS_OF) == SNAPSHOTS[3:]


def test_the_replay_after_a_reset_restarts_the_high_and_the_latch() -> None:
    before = drawdown_latch(latch_points(SNAPSHOTS, as_of=AS_OF))
    assert before.terminal is True  # 30% under the old high
    fresh = since_reset(SNAPSHOTS, AS_OF - timedelta(days=1), as_of=AS_OF)
    after = drawdown_latch(latch_points(fresh, as_of=AS_OF))
    assert (after.status, after.terminal, after.hwm) == (LatchStatus.ARMED, False, 100.0)
