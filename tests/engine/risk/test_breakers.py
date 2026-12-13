"""Tests for the circuit breakers: daily loss, and the drawdown latch with flatten and re-arm."""

import dataclasses
import random
from datetime import date, timedelta

import pytest

from hedge_fund.domain.risk import BreakerState, LatchPoint, LatchState, LatchStatus, NavPoint
from hedge_fund.engine.risk.breakers import (
    DEFAULT_BREAKERS,
    EMPTY_LATCH,
    BreakerParams,
    check_breakers,
    drawdown_latch,
    latch_history,
    validate_breakers,
)

NAN = float("nan")
INF = float("inf")
START = date(2026, 9, 1)
# Dyadic thresholds make "exactly at the threshold" exact in binary floating point:
# 31 / 32 - 1 == -1 / 32 and 1 - 7 / 8 == 1 / 8 with no rounding.
DYADIC = BreakerParams(daily_loss=1 / 32, drawdown=1 / 8)
QUIET = BreakerState(daily_loss=0.0, drawdown=0.0, daily_tripped=False, drawdown_tripped=False)


def _nav(*values: float) -> tuple[NavPoint, ...]:
    return tuple(NavPoint(date=START + timedelta(days=i), nav=v) for i, v in enumerate(values))


def _day(offset: int) -> date:
    return START + timedelta(days=offset)


def _points(*rows: tuple[int, float, bool]) -> tuple[LatchPoint, ...]:
    """One LatchPoint per (day offset from START, nav, is_flat) row."""
    return tuple(LatchPoint(date=_day(d), nav=v, is_flat=f) for d, v, f in rows)


def _unflat(nav: tuple[NavPoint, ...]) -> tuple[LatchPoint, ...]:
    return tuple(LatchPoint(date=p.date, nav=p.nav, is_flat=False) for p in nav)


def _check(nav: tuple[NavPoint, ...], *, params: BreakerParams = DEFAULT_BREAKERS) -> BreakerState:
    """``check_breakers`` with the latch of a book that is never flat (it never re-arms)."""
    return check_breakers(nav, drawdown_latch(_unflat(nav), params=params), params=params)


# --- params ----------------------------------------------------------------


def test_default_params() -> None:
    assert BreakerParams(daily_loss=0.025, drawdown=0.08, rearm_after_days=28) == DEFAULT_BREAKERS


@pytest.mark.parametrize("field", ["daily_loss", "drawdown"])
@pytest.mark.parametrize("value", [NAN, INF, True, "x"])
def test_rejects_non_finite_or_non_numeric_thresholds(field: str, value: object) -> None:
    params = dataclasses.replace(DEFAULT_BREAKERS, **{field: value})
    with pytest.raises(ValueError, match=f"{field} must be a finite number"):
        _check((), params=params)


@pytest.mark.parametrize("field", ["daily_loss", "drawdown"])
@pytest.mark.parametrize("value", [0, 0.0, -0.1, 1, 1.0, 1.5])
def test_rejects_thresholds_outside_zero_one(field: str, value: float) -> None:
    params = dataclasses.replace(DEFAULT_BREAKERS, **{field: value})
    with pytest.raises(ValueError, match=f"0 < {field} < 1"):
        _check((), params=params)


def test_type_errors_precede_range_errors() -> None:
    with pytest.raises(ValueError, match="drawdown must be a finite number"):
        validate_breakers(BreakerParams(daily_loss=2.0, drawdown=NAN))


def test_accepts_thresholds_just_inside_zero_one() -> None:
    validate_breakers(BreakerParams(daily_loss=1e-9, drawdown=0.999))


# --- breakers --------------------------------------------------------------


def test_empty_history_trips_nothing() -> None:
    assert _check(()) == QUIET


def test_single_point_has_no_daily_loss_and_no_drawdown() -> None:
    assert _check(_nav(100.0)) == QUIET


@pytest.mark.parametrize(
    ("last", "tripped"),
    [(31.0, True), (31.0 - 1e-6, True), (31.0 + 1e-6, False)],
    ids=["at", "past", "short"],
)
def test_daily_loss_threshold_is_inclusive(last: float, tripped: bool) -> None:
    # 32 -> 31 is a -1/32 day; the drawdown (also 1/32) stays below 1/8.
    state = _check(_nav(32.0, last), params=DYADIC)
    assert state.daily_tripped is tripped
    assert state.drawdown_tripped is False
    assert state.daily_loss == pytest.approx(last / 32 - 1)


def test_daily_loss_at_the_threshold_is_exact() -> None:
    assert _check(_nav(32.0, 31.0), params=DYADIC).daily_loss == -1 / 32


@pytest.mark.parametrize(
    ("last", "tripped"),
    [(7.0, True), (7.0 - 1e-6, True), (7.0 + 1e-6, False)],
    ids=["at", "past", "short"],
)
def test_drawdown_threshold_is_inclusive(last: float, tripped: bool) -> None:
    # A slow slide from the peak 8 (every day above -1/32): only the last point can reach 1/8.
    state = _check(_nav(8.0, 7.8, 7.6, 7.4, 7.2, last), params=DYADIC)
    assert state.drawdown_tripped is tripped
    assert state.daily_tripped is False
    assert state.drawdown == pytest.approx(1 - last / 8)


def test_default_thresholds() -> None:
    assert _check(_nav(100.0, 97.0)).daily_tripped is True  # -3%
    assert _check(_nav(100.0, 98.0)).daily_tripped is False  # -2%
    assert _check(_nav(100.0, 90.0, 91.0)).drawdown_tripped is True  # 9%
    assert _check(_nav(100.0, 98.0, 96.0, 94.0, 93.0)).drawdown_tripped is False  # 7%


@pytest.mark.parametrize(
    ("peak", "last"),
    [(100.0, 92.0), (50.0, 46.0), (1_000_000.0, 920_000.0), (12.5, 11.5)],
)
def test_drawdown_trips_at_exactly_the_default_limit_despite_float_rounding(
    peak: float, last: float
) -> None:
    state = _check(_nav(peak, last))
    assert state.drawdown_tripped is True
    assert state.drawdown == 1 - last / peak  # reported value stays the raw computation


@pytest.mark.parametrize(
    ("before", "after"),
    [(99.0, 96.525), (100.0, 97.5), (40.0, 39.0), (80.0, 78.0)],  # only 99 -> 96.525 misses
)
def test_daily_loss_trips_at_exactly_the_default_limit_despite_float_rounding(
    before: float, after: float
) -> None:
    state = _check(_nav(before, after))
    assert state.daily_tripped is True
    assert state.daily_loss == after / before - 1  # reported value stays the raw computation


def test_just_inside_the_default_limits_does_not_trip() -> None:
    drawdown = _check(_nav(100.0, 92.01))
    assert drawdown.drawdown_tripped is False
    daily = _check(_nav(100.0, 97.51))
    assert daily.daily_tripped is False


def test_a_new_high_while_armed_resets_the_drawdown() -> None:
    state = _check(_nav(100.0, 95.0, 101.0))
    assert state.drawdown == 0.0
    assert state.drawdown_tripped is False


def test_drawdown_is_measured_from_the_running_peak() -> None:
    # 110 is above the first point but 8.3% below the 120 peak; the last day is -1.8%.
    state = _check(_nav(100.0, 120.0, 112.0, 110.0))
    assert state.drawdown == pytest.approx(1 - 110 / 120)
    assert state.drawdown_tripped is True
    assert state.daily_tripped is False


@pytest.mark.parametrize("value", [0.0, -1.0, NAN, INF, True])
def test_rejects_non_positive_or_non_finite_nav(value: float) -> None:
    with pytest.raises(ValueError, match="nav must be a finite number > 0"):
        _check(_nav(100.0, value))


@pytest.mark.parametrize(
    "history",
    [
        (NavPoint(START, 100.0), NavPoint(START, 101.0)),
        (NavPoint(START + timedelta(days=1), 100.0), NavPoint(START, 101.0)),
    ],
    ids=["duplicate", "descending"],
)
def test_rejects_dates_not_strictly_ascending(history: tuple[NavPoint, ...]) -> None:
    with pytest.raises(ValueError, match="strictly ascending"):
        _check(history)


def test_a_new_high_after_a_trip_does_not_clear_it() -> None:
    # The book never went flat: the latch holds and its peak stays at 100.
    state = _check(_nav(100.0, 90.0, 101.0))
    assert state.drawdown_tripped is True
    assert state.drawdown == pytest.approx(-0.01)


def test_the_drawdown_is_measured_from_the_latch_peak_not_the_all_time_high() -> None:
    # Tripped at 90, flat from day 2, re-armed on day 30 at 85: level with the re-based peak.
    points = _points((0, 100.0, False), (1, 90.0, False), (2, 90.0, True), (30, 85.0, True))
    nav = tuple(NavPoint(p.date, p.nav) for p in points)
    state = check_breakers(nav, drawdown_latch(points))
    assert state.drawdown == 0.0
    assert state.drawdown_tripped is False
    assert state.daily_loss == pytest.approx(85 / 90 - 1)


def test_a_non_empty_history_needs_a_latch_with_a_peak() -> None:
    with pytest.raises(ValueError, match="the latch has no peak"):
        check_breakers(_nav(100.0), EMPTY_LATCH)


def test_an_empty_history_trips_nothing_whatever_the_latch() -> None:
    latched = LatchState(LatchStatus.LATCHED, START, None, 100.0, None)
    assert check_breakers((), latched) == QUIET


# --- drawdown latch ----------------------------------------------------------


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "x"])
def test_rejects_a_rearm_after_days_that_is_not_a_positive_int(value: object) -> None:
    params = dataclasses.replace(DEFAULT_BREAKERS, rearm_after_days=value)
    with pytest.raises(ValueError, match="rearm_after_days must be an int >= 1"):
        drawdown_latch((), params=params)


def test_invalid_thresholds_are_rejected_before_the_series() -> None:
    with pytest.raises(ValueError, match="0 < drawdown < 1"):
        drawdown_latch((), params=BreakerParams(drawdown=1.0))


def test_an_empty_series_is_armed_with_no_peak() -> None:
    assert drawdown_latch(()) == EMPTY_LATCH
    assert LatchState(LatchStatus.ARMED, None, None, None, None) == EMPTY_LATCH
    assert latch_history(()) == ()


def test_a_flat_nav_series_never_latches() -> None:
    points = _points((0, 100.0, False), (1, 100.0, False), (2, 100.0, True))
    assert drawdown_latch(points) == LatchState(LatchStatus.ARMED, None, None, 100.0, None)


def test_an_exact_eight_percent_drawdown_latches() -> None:
    points = _points((0, 100.0, False), (1, 92.0, False))
    assert drawdown_latch(points) == LatchState(LatchStatus.LATCHED, _day(1), None, 100.0, None)


def test_a_trip_with_no_flat_snapshot_stays_latched_past_the_cooldown() -> None:
    points = _points((0, 100.0, False), (1, 90.0, False), (60, 95.0, False))
    assert drawdown_latch(points) == LatchState(LatchStatus.LATCHED, _day(1), None, 100.0, None)


def test_a_latched_book_that_is_not_flat_ignores_a_recovery() -> None:
    points = _points((0, 100.0, False), (1, 90.0, False), (2, 120.0, False))
    assert drawdown_latch(points) == LatchState(LatchStatus.LATCHED, _day(1), None, 100.0, None)


def test_flat_on_day_f_rearms_at_the_first_snapshot_on_or_after_f_plus_28_days() -> None:
    # Flat from day 3, so the cooldown ends on day 31; day 30 is still latched.
    points = _points(
        (0, 100.0, False),
        (1, 90.0, False),
        (3, 89.0, True),
        (30, 88.0, True),
        (31, 87.0, True),
        (40, 86.0, True),
    )
    assert drawdown_latch(points[:4]) == LatchState(
        LatchStatus.LATCHED, _day(1), _day(3), 100.0, None
    )
    assert drawdown_latch(points[:5]) == LatchState(
        LatchStatus.ARMED, _day(1), _day(3), 87.0, _day(31)
    )
    assert drawdown_latch(points).peak == 87.0  # 86 is 1.1% under the re-based peak


def test_a_sparse_series_rearms_at_the_first_snapshot_past_the_cooldown() -> None:
    points = _points((0, 100.0, False), (1, 90.0, False), (2, 90.0, True), (45, 91.0, True))
    assert drawdown_latch(points) == LatchState(LatchStatus.ARMED, _day(1), _day(2), 91.0, _day(45))


def test_a_second_eight_percent_drop_from_the_new_peak_latches_again() -> None:
    points = _points(
        (0, 100.0, False),
        (1, 90.0, False),
        (3, 89.0, True),
        (31, 87.0, True),
        (32, 80.04, False),  # 87 * 0.92
    )
    assert drawdown_latch(points) == LatchState(LatchStatus.LATCHED, _day(32), None, 87.0, _day(31))


def test_a_trip_on_a_flat_point_does_not_start_the_cooldown() -> None:
    # Rule (a): the flat-looking trip day may hide unfilled opg buys; the count starts on day 2.
    points = _points(
        (0, 100.0, False), (1, 90.0, True), (2, 90.0, True), (29, 90.0, True), (30, 90.0, True)
    )
    assert drawdown_latch(points[:4]) == LatchState(
        LatchStatus.LATCHED, _day(1), _day(2), 100.0, None
    )
    assert drawdown_latch(points).rearm_date == _day(30)


def test_a_flat_looking_point_while_armed_does_not_touch_the_latch() -> None:
    # Rule (b): an armed book may look flat with buys pending; nothing is counted.
    points = _points((0, 100.0, True), (1, 99.0, True), (2, 100.0, False))
    assert drawdown_latch(points) == LatchState(LatchStatus.ARMED, None, None, 100.0, None)


def test_no_new_trip_while_latched() -> None:
    points = _points((0, 100.0, False), (1, 90.0, False), (2, 85.0, False))  # 15%: inside the cap
    assert drawdown_latch(points) == LatchState(LatchStatus.LATCHED, _day(1), None, 100.0, None)


def test_after_a_rearm_the_next_trip_is_measured_from_the_rebased_peak() -> None:
    # 79 is 21% under the old peak 100 but only 7.1% under the re-based 85 (the total cap is
    # lifted here: the default 20% cap would trip it terminally, see the terminal tests).
    points = _points(
        (0, 100.0, False), (1, 90.0, False), (2, 90.0, True), (30, 85.0, True), (31, 79.0, False)
    )
    params = BreakerParams(max_total_drawdown=0.5)
    assert drawdown_latch(points, params=params) == LatchState(
        LatchStatus.ARMED, _day(1), _day(2), 85.0, _day(30)
    )


# --- terminal latch at the total drawdown cap ----------------------------------


def test_default_total_drawdown_cap() -> None:
    assert DEFAULT_BREAKERS.max_total_drawdown == 0.20


@pytest.mark.parametrize("value", [0.0, 1.0, NAN, True, "x"])
def test_rejects_an_invalid_total_drawdown_cap(value: object) -> None:
    params = dataclasses.replace(DEFAULT_BREAKERS, max_total_drawdown=value)
    with pytest.raises(ValueError, match="max_total_drawdown"):
        drawdown_latch((), params=params)


def test_a_round_that_rearms_inside_the_cap_still_rearms() -> None:
    # 15% under the all-time high at the re-arm date: below the 20% cap.
    points = _points((0, 100.0, False), (1, 92.0, False), (2, 90.0, True), (30, 85.0, True))
    latch = drawdown_latch(points)
    assert latch.status is LatchStatus.ARMED
    assert latch.terminal is False
    assert latch.peak == 85.0
    assert latch.hwm == 100.0


def test_cumulative_rounds_reaching_the_cap_stay_latched_at_the_rearm_date_and_beyond() -> None:
    points = _points(
        (0, 100.0, False),
        (1, 92.0, False),  # round 1 trips (8% from 100)
        (2, 92.0, True),
        (30, 92.0, True),  # re-arms: 8% under the all-time high
        (31, 84.64, False),  # round 2 trips (8% from 92), 15.4% under the all-time high
        (32, 80.0, True),  # flat, 20% under the all-time high
        (60, 80.0, True),  # the re-arm date (flat day 32 + 28)
    )
    assert drawdown_latch(points[:5]).terminal is False
    for extra in ((61, 120.0, True), (400, 150.0, True)):
        latch = drawdown_latch(_points(*_rows(points), extra))
        assert latch.status is LatchStatus.LATCHED
        assert latch.terminal is True
        assert latch.rearm_date == _day(30)  # never re-armed again
        assert latch.hwm == extra[1]  # the all-time high is never re-based


def test_an_armed_slow_bleed_to_the_cap_trips_terminally() -> None:
    # Re-armed at 85 (15% under 100); 80 is only 5.9% under the re-based peak but 20% under
    # the all-time high.
    points = _points(
        (0, 100.0, False),
        (1, 90.0, False),
        (2, 90.0, True),
        (30, 85.0, True),
        (31, 82.0, False),
    )
    assert drawdown_latch(points).status is LatchStatus.ARMED
    latch = drawdown_latch((*points, *_points((32, 80.0, False))))
    assert latch.status is LatchStatus.LATCHED
    assert latch.terminal is True
    assert latch.trip_date == _day(32)
    assert latch.flat_date is None


def test_a_terminal_latch_still_records_its_flat_date() -> None:
    # The cycle flattens and then cools down through the usual paths.
    points = _points((0, 100.0, False), (1, 79.0, False), (2, 79.0, True), (60, 79.0, True))
    latch = drawdown_latch(points)
    assert (latch.status, latch.terminal, latch.flat_date) == (LatchStatus.LATCHED, True, _day(2))


def test_the_all_time_high_follows_new_highs_while_latched() -> None:
    points = _points((0, 100.0, False), (1, 90.0, False), (2, 130.0, False))
    assert drawdown_latch(points).hwm == 130.0


def test_a_latch_from_before_the_cap_loads_with_the_peak_and_not_terminal() -> None:
    old = LatchState(LatchStatus.LATCHED, START, None, 100.0, None)
    assert old.hwm is None
    assert old.terminal is False
    state = check_breakers(_nav(100.0, 90.0), old)
    assert state.drawdown_tripped is True
    assert state.terminal is False


def test_the_breaker_state_reports_a_terminal_latch() -> None:
    points = _points((0, 100.0, False), (1, 79.0, False))
    nav = tuple(NavPoint(p.date, p.nav) for p in points)
    state = check_breakers(nav, drawdown_latch(points))
    assert state.drawdown_tripped is True
    assert state.terminal is True


@pytest.mark.parametrize("flat_at_breach", [True, False])
def test_a_cap_breach_while_latched_is_terminal_even_after_a_full_recovery(
    flat_at_breach: bool,
) -> None:
    # Tripped at 8% (day 1), flat day 2 (re-arm date day 30). Day 5 is 21% under the all-time
    # high, day 6 recovers to the high: at the re-arm date the book is back at 0% drawdown.
    points = _points(
        (0, 100.0, False),
        (1, 92.0, False),
        (2, 92.0, True),
        (5, 79.0, flat_at_breach),
        (6, 100.0, True),
        (30, 100.0, True),
        (31, 100.0, True),
    )
    assert drawdown_latch(points[:3]).terminal is False
    for state in latch_history(points)[3:]:
        assert state.status is LatchStatus.LATCHED
        assert state.terminal is True
    assert drawdown_latch(points).rearm_date is None


def test_a_breach_while_armed_stays_terminal_after_the_trip() -> None:
    points = _points((0, 100.0, False), (1, 79.0, False), (2, 100.0, True), (400, 100.0, True))
    states = latch_history(points)
    assert states[0].terminal is False
    assert all(s.terminal for s in states[1:])


@pytest.mark.parametrize("field", ["max_total_drawdown", "drawdown"])
def test_a_tiny_cap_never_trips_at_zero_loss(field: str) -> None:
    params = BreakerParams(**{field: 1e-10})  # below the float tolerance
    flat_nav = _points((0, 100.0, False), (1, 100.0, False), (2, 100.0, True))
    for state in latch_history(flat_nav, params=params):
        assert state.status is LatchStatus.ARMED
        assert state.terminal is False


def test_a_tiny_cap_still_trips_at_a_real_loss() -> None:
    params = BreakerParams(max_total_drawdown=1e-10, drawdown=0.5)
    latch = drawdown_latch(_points((0, 100.0, False), (1, 99.0, False)), params=params)
    assert (latch.status, latch.terminal) == (LatchStatus.LATCHED, True)


def _rows(points: tuple[LatchPoint, ...]) -> list[tuple[int, float, bool]]:
    return [((p.date - START).days, p.nav, p.is_flat) for p in points]


@pytest.mark.parametrize("value", [0.0, -1.0, NAN, INF, True])
def test_a_nav_at_or_below_zero_still_raises(value: float) -> None:
    with pytest.raises(ValueError, match="nav must be a finite number > 0"):
        drawdown_latch(_points((0, 100.0, False), (1, value, False)))


def test_latch_dates_must_be_strictly_ascending() -> None:
    with pytest.raises(ValueError, match="strictly ascending"):
        drawdown_latch(_points((1, 100.0, False), (0, 100.0, False)))


@pytest.mark.parametrize("seed", range(100))
def test_prefix_replay_is_deterministic(seed: int) -> None:
    rng = random.Random(seed)
    day, rows = 0, []
    for _ in range(rng.randint(1, 60)):
        day += rng.randint(1, 10)
        rows.append((day, rng.choice((rng.uniform(50.0, 150.0), 100.0, 92.0)), rng.random() < 0.4))
    points = _points(*rows)
    states = latch_history(points)
    assert latch_history(points) == states
    assert [drawdown_latch(points[: end + 1]) for end in range(len(points))] == list(states)
