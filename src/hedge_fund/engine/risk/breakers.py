"""Circuit breakers: the daily loss at the latest NAV point and the drawdown latch."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import cast

from hedge_fund.domain.risk import (
    BreakerState,
    LatchPoint,
    LatchState,
    LatchStatus,
    NavHistory,
    NavPoint,
)


@dataclass(frozen=True)
class BreakerParams:
    """Trip on a last daily return <= -daily_loss or a drawdown >= drawdown (fractions).

    ``rearm_after_days`` is the cooldown in calendar days between snapshot dates, counted
    from the first flat snapshot after a drawdown trip. ``max_total_drawdown`` caps the drawdown
    from the all-time high NAV (never re-based): reaching it latches terminally.
    """

    daily_loss: float = 0.025
    drawdown: float = 0.08
    rearm_after_days: int = 28
    max_total_drawdown: float = 0.20


DEFAULT_BREAKERS = BreakerParams()

_TOLERANCE = 1e-9  # float rounding at an inclusive limit must not defeat the trip

EMPTY_LATCH = LatchState(
    status=LatchStatus.ARMED, trip_date=None, flat_date=None, peak=None, rearm_date=None
)


def drawdown_reached(drawdown: float, params: BreakerParams) -> bool:
    """``drawdown`` is at or past ``params.drawdown`` (inclusive, within the float tolerance).

    A zero drawdown never trips, however small the threshold.
    """
    return drawdown > 0 and drawdown >= params.drawdown - _TOLERANCE


def total_drawdown_reached(drawdown: float, params: BreakerParams) -> bool:
    """``drawdown`` from the all-time high is at or past ``params.max_total_drawdown``.

    Inclusive within the float tolerance; a zero drawdown never reaches the cap.
    """
    return drawdown > 0 and drawdown >= params.max_total_drawdown - _TOLERANCE


def drawdown_latch(
    points: Sequence[LatchPoint], *, params: BreakerParams = DEFAULT_BREAKERS
) -> LatchState:
    """The latch after replaying ``points``: ``latch_history``'s last state, or EMPTY_LATCH."""
    states = latch_history(points, params=params)
    return states[-1] if states else EMPTY_LATCH


def latch_history(
    points: Sequence[LatchPoint], *, params: BreakerParams = DEFAULT_BREAKERS
) -> tuple[LatchState, ...]:
    """The drawdown latch after each of ``points`` (dates strictly ascending), in order.

    The replay starts ARMED with the peak at the first NAV. ARMED: the peak follows new highs,
    and a drawdown from it that reaches ``params.drawdown`` (inclusive) goes LATCHED on that
    date, clearing ``flat_date``. LATCHED: the first flat point dated strictly after the trip
    sets ``flat_date`` (the trip point's own flatness is ignored); NAV recoveries are ignored
    and no new trip can happen. With ``flat_date`` set, the first point dated on or after
    ``flat_date + rearm_after_days`` re-arms, re-basing the peak to its NAV. A trip with no
    later flat point stays LATCHED. The all-time high (``hwm``) is never re-based; a drawdown
    from it reaching ``params.max_total_drawdown`` at any point, ARMED or LATCHED, makes the
    latch terminal for good: it trips if ARMED and never re-arms. Raises ValueError on invalid
    params or a malformed series
    (a NAV that is not finite and > 0, or dates not strictly ascending).
    """
    validate_breakers(params)
    validate_nav(tuple(NavPoint(date=point.date, nav=point.nav) for point in points))
    states: list[LatchState] = []
    state = EMPTY_LATCH
    for point in points:
        state = _step(state, point, params)
        states.append(state)
    return tuple(states)


def _step(state: LatchState, point: LatchPoint, params: BreakerParams) -> LatchState:
    """One point of the replay."""
    known_high = state.hwm if state.hwm is not None else state.peak  # older latches: the peak
    hwm = point.nav if known_high is None else max(known_high, point.nav)
    # a book that ever reaches the cap is terminal, whatever its status: sticky
    terminal = state.terminal or total_drawdown_reached(1 - point.nav / hwm, params)
    state = replace(state, hwm=hwm, terminal=terminal)
    if state.status is LatchStatus.ARMED:
        peak = point.nav if state.peak is None else max(state.peak, point.nav)
        if terminal or drawdown_reached(1 - point.nav / peak, params):
            return replace(
                state, status=LatchStatus.LATCHED, trip_date=point.date, flat_date=None, peak=peak
            )
        return replace(state, peak=peak)
    if state.flat_date is None:
        tripped = cast(date, state.trip_date)  # always set while LATCHED
        if point.is_flat and point.date > tripped:
            return replace(state, flat_date=point.date)
        return state
    if not terminal and point.date >= state.flat_date + timedelta(days=params.rearm_after_days):
        return replace(state, status=LatchStatus.ARMED, peak=point.nav, rearm_date=point.date)
    return state  # a terminal latch never re-arms


def check_breakers(
    nav: NavHistory, latch: LatchState, *, params: BreakerParams = DEFAULT_BREAKERS
) -> BreakerState:
    """Both breakers at the latest NAV point.

    ``daily_loss`` is ``nav_t / nav_{t-1} - 1`` (0 with fewer than two points), tripped at or
    below ``-params.daily_loss``. The drawdown is the latch's: ``drawdown`` is
    ``1 - nav_t / latch.peak`` and ``drawdown_tripped`` is True while the latch is LATCHED.
    ``terminal`` mirrors the latch's. ``latch`` must be ``drawdown_latch`` over the same snapshots as ``nav``. An empty history
    trips nothing. Raises ValueError on invalid params, a malformed history, or a non-empty
    history with a latch that has no peak.
    """
    validate_breakers(params)
    validate_nav(nav)
    if not nav:
        return BreakerState(
            daily_loss=0.0, drawdown=0.0, daily_tripped=False, drawdown_tripped=False
        )
    if latch.peak is None:
        raise ValueError("the latch has no peak: it was replayed over no points")
    last = nav[-1].nav
    daily = last / nav[-2].nav - 1 if len(nav) > 1 else 0.0
    return BreakerState(
        daily_loss=daily,
        drawdown=1 - last / latch.peak,
        daily_tripped=daily_tripped(daily, params),
        drawdown_tripped=latch.status is LatchStatus.LATCHED,
        terminal=latch.terminal,
    )


def daily_tripped(daily: float, params: BreakerParams) -> bool:
    """A daily return at or below ``-params.daily_loss`` (inclusive, within the tolerance)."""
    return daily <= -params.daily_loss + _TOLERANCE


def validate_breakers(params: BreakerParams) -> None:
    """Type check first: bool and NaN would slip past plain range comparisons."""
    names = ("daily_loss", "drawdown", "max_total_drawdown")
    for name in names:
        value = getattr(params, name)
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number, got {value!r}")
    for name in names:
        value = getattr(params, name)
        if not 0 < value < 1:
            raise ValueError(f"{name} must satisfy 0 < {name} < 1, got {value!r}")
    days = params.rearm_after_days
    if isinstance(days, bool) or not isinstance(days, int) or days < 1:
        raise ValueError(f"rearm_after_days must be an int >= 1, got {days!r}")


def validate_nav(nav: NavHistory) -> None:
    """Every nav a finite number > 0 and dates strictly ascending (hence unique)."""
    for point in nav:
        value = point.nav
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or not value > 0
        ):
            raise ValueError(f"nav must be a finite number > 0, got {value!r} on {point.date}")
    for before, after in itertools.pairwise(nav):
        if not before.date < after.date:
            raise ValueError(
                f"NAV dates must be strictly ascending, got {after.date} after {before.date}"
            )
