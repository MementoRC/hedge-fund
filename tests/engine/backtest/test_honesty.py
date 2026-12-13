"""Honesty counts of a backtest."""

from __future__ import annotations

import itertools
import random
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta

import pytest

from hedge_fund.domain.backtest import SimEvent, SimEventKind
from hedge_fund.domain.cycle import CycleOutcome
from hedge_fund.domain.risk import LatchPoint, LatchStatus, NavPoint
from hedge_fund.engine.backtest.honesty import breaker_days, honesty, longest_halt_streak
from hedge_fund.engine.risk.breakers import BreakerParams, drawdown_latch
from tests.viz.builders import make_points

D0 = date(2024, 1, 1)


def _curve(*values: float) -> tuple[NavPoint, ...]:
    return tuple(NavPoint(date=D0 + timedelta(days=i), nav=v) for i, v in enumerate(values))


# --- breaker_days ---


def test_breaker_days_hand_counted():
    # daily (-2.5%): 100->97, 104->100, 98->95. drawdown (8%) from 104: latched at 95, 94
    curve = _curve(100.0, 97.0, 104.0, 100.0, 98.0, 95.0, 94.0)
    assert breaker_days(curve, make_points(curve)) == (3, 2)


def test_breaker_days_use_the_given_params():
    # daily (-0.5%): 100->99, 99->98. drawdown (1.5%): 98
    curve = _curve(100.0, 99.0, 98.0)
    params = BreakerParams(daily_loss=0.005, drawdown=0.015)
    assert breaker_days(curve, make_points(curve), params=params) == (2, 1)


def test_an_empty_curve_has_no_breaker_days():
    assert breaker_days((), ()) == (0, 0)


def test_drawdown_breaker_days_count_the_days_the_latch_is_latched():
    # Tripped on day 1, flat from day 2, re-armed on day 30 (2 + 28): days 1..29 are latched,
    # although every day after the trip is 10% under the first peak.
    curve = _curve(100.0, 90.0, *[90.0] * 29)
    points = tuple(LatchPoint(p.date, p.nav, is_flat=i >= 2) for i, p in enumerate(curve))
    assert breaker_days(curve, points) == (1, 29)


@pytest.mark.parametrize("seed", range(200))
def test_breaker_days_match_the_per_prefix_checks(seed):
    rng = random.Random(seed)
    values = [
        rng.choice((rng.uniform(1.0, 200.0), 100.0, 92.0, 97.5)) for _ in range(rng.randint(1, 40))
    ]
    curve = _curve(*values)
    points = tuple(LatchPoint(p.date, p.nav, is_flat=rng.random() < 0.3) for p in curve)
    daily = sum(
        after.nav / before.nav - 1 <= -0.025 + 1e-9 for before, after in itertools.pairwise(curve)
    )
    latched = sum(
        drawdown_latch(points[: end + 1]).status is LatchStatus.LATCHED
        for end in range(len(points))
    )
    assert breaker_days(curve, points) == (daily, latched)


# --- honesty ---


@dataclass(frozen=True)
class _Facts:
    outcome: CycleOutcome
    price_unresolved: Mapping[str, str] = field(default_factory=dict)
    fundamentals_unresolved: Mapping[str, str] = field(default_factory=dict)


def _event(kind, *, ticker="AAA", reason=None):
    return SimEvent(day=D0, kind=kind, ticker=ticker, shares=0, price=0.0, cash=0.0, reason=reason)


CURVE = _curve(100.0, 97.0, 104.0)  # one daily trip (-3%), no drawdown trip


def test_honesty_counts_distinct_tickers_and_events():
    reports = (
        _Facts(
            CycleOutcome.SUBMITTED,
            price_unresolved={"AAA": "no_prices", "BBB": "no_sector"},
            fundamentals_unresolved={"CCC": "no facts"},
        ),
        _Facts(
            CycleOutcome.BLOCKED,
            price_unresolved={"AAA": "no_prices", "DDD": "no_prices"},
            fundamentals_unresolved={"CCC": "no facts", "EEE": "no cik"},
        ),
        _Facts(CycleOutcome.HALTED_PREFLIGHT),
    )
    events = (
        _event(SimEventKind.DELIST, ticker="XXX"),
        _event(SimEventKind.DELIST, ticker="XXX"),
        _event(SimEventKind.REJECT, reason="no open"),
        _event(SimEventKind.REJECT, reason="no open"),
        _event(SimEventKind.REJECT, reason="not trading"),
        _event(SimEventKind.FILL),
    )
    result = honesty(reports, events, CURVE, flagged=("Q", "Q", "DOW"), points=make_points(CURVE))
    assert result.price_unresolved == {"no_prices": 2, "no_sector": 1}
    assert result.fundamentals_unresolved == 2
    assert result.flagged_excluded == 2
    assert result.stopped_trading == 1
    assert result.rejects == {"no open": 2, "not trading": 1}
    assert (result.daily_breaker_days, result.drawdown_breaker_days) == (1, 0)
    assert result.outcomes == {"blocked": 1, "halted-preflight": 1, "submitted": 1}


def test_honesty_of_a_quiet_run_is_all_zero():
    quiet = _curve(100.0, 100.0, 100.0)
    result = honesty((), (), quiet, flagged=(), points=make_points(quiet))
    assert (result.daily_breaker_days, result.drawdown_breaker_days) == (0, 0)
    assert (result.price_unresolved, result.rejects, result.outcomes) == ({}, {}, {})
    assert (result.fundamentals_unresolved, result.flagged_excluded, result.stopped_trading) == (
        0,
        0,
        0,
    )


H = CycleOutcome.HALTED_PREFLIGHT
OK = CycleOutcome.SUBMITTED


@pytest.mark.parametrize(
    ("outcomes", "streak"),
    [
        ((), 0),
        ((OK, CycleOutcome.BLOCKED, CycleOutcome.NOTHING_TO_DO), 0),
        ((H, H, OK, H), 2),
        ((H, OK, H, H, H, OK, H, H), 3),
        ((H, H, H, H), 4),
        ((H, H, CycleOutcome.BLOCKED, H, H), 2),
    ],
)
def test_longest_halt_streak(outcomes, streak):
    assert longest_halt_streak(outcomes) == streak


def test_honesty_reports_the_halt_streak_of_the_reports():
    reports = tuple(_Facts(o) for o in (H, H, H, OK, H))
    result = honesty(reports, (), CURVE, flagged=(), points=make_points(CURVE), max_halt_streak=2)
    assert result.max_halt_streak == 3
    assert result.halt_streak_exceeded is True


def test_honesty_does_not_flag_a_streak_at_the_limit():
    reports = tuple(_Facts(o) for o in (H, H, OK, H))
    result = honesty(reports, (), CURVE, flagged=(), points=make_points(CURVE), max_halt_streak=2)
    assert result.max_halt_streak == 2
    assert result.halt_streak_exceeded is False


def test_honesty_records_the_limit_it_compared_against():
    result = honesty((), (), CURVE, flagged=(), points=make_points(CURVE), max_halt_streak=4)
    assert result.halt_streak_limit == 4


def test_a_negative_halt_limit_is_rejected():
    with pytest.raises(ValueError, match="max_halt_streak"):
        honesty((), (), CURVE, flagged=(), points=make_points(CURVE), max_halt_streak=-1)


def test_a_reject_without_a_reason_raises():
    with pytest.raises(ValueError, match="without a reason"):
        honesty((), (_event(SimEventKind.REJECT),), CURVE, flagged=(), points=make_points(CURVE))


F = CycleOutcome.FLATTENED_BREAKER
C = CycleOutcome.HALTED_COOLDOWN


def test_honesty_counts_flattens_and_cooldown_cycles():
    reports = tuple(_Facts(o) for o in (OK, F, C, OK, F, C, C, OK))
    result = honesty(reports, (), CURVE, flagged=(), points=make_points(CURVE))
    assert (result.flatten_count, result.cooldown_cycles) == (2, 3)


def test_a_normal_cooldown_does_not_exceed_the_default_halt_limit():
    # A 28-day cooldown spans one or two monthly cycles: well under the limit of 6.
    reports = tuple(_Facts(o) for o in (OK, F, C, C, OK))
    result = honesty(reports, (), CURVE, flagged=(), points=make_points(CURVE))
    assert result.max_halt_streak == 3
    assert (result.halt_streak_limit, result.halt_streak_exceeded) == (6, False)


def test_a_flatten_counts_as_a_halt_in_the_streak():
    assert longest_halt_streak((H, C, C, F, C)) == 5
    assert longest_halt_streak((OK, F, C, C, OK)) == 3
