"""Honesty counts of a backtest: what was dropped, rejected, closed out, tripped or flattened. Pure."""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Protocol

from hedge_fund.domain.backtest import Honesty, SimEvent, SimEventKind
from hedge_fund.domain.cycle import HALT_OUTCOMES, CycleOutcome
from hedge_fund.domain.risk import LatchPoint, LatchStatus, NavHistory
from hedge_fund.engine.risk.breakers import (
    DEFAULT_BREAKERS,
    BreakerParams,
    daily_tripped,
    latch_history,
    validate_breakers,
    validate_nav,
)


def breaker_days(
    nav: NavHistory, points: Sequence[LatchPoint], *, params: BreakerParams = DEFAULT_BREAKERS
) -> tuple[int, int]:
    """Days the daily-loss breaker would trip on ``nav``, and days the drawdown latch replayed
    over ``points`` is LATCHED (trip day included, re-arm day not), in that order."""
    validate_breakers(params)
    validate_nav(nav)
    daily = sum(
        daily_tripped(after.nav / before.nav - 1, params)
        for before, after in itertools.pairwise(nav)
    )
    latched = sum(
        state.status is LatchStatus.LATCHED for state in latch_history(points, params=params)
    )
    return daily, latched


DEFAULT_MAX_HALT_STREAK = 6  # consecutive halted rebalances tolerated before the run is flagged


def longest_halt_streak(outcomes: Iterable[CycleOutcome]) -> int:
    """Longest run of consecutive outcomes that are halts (``HALT_OUTCOMES``, flattens included)."""
    longest = current = 0
    for outcome in outcomes:
        current = current + 1 if outcome in HALT_OUTCOMES else 0
        longest = max(longest, current)
    return longest


class CycleFacts(Protocol):
    """The parts of a ``CycleReport`` the counts read."""

    @property
    def outcome(self) -> CycleOutcome:
        """How the cycle ended."""

    @property
    def price_unresolved(self) -> Mapping[str, str]:
        """Ticker -> reason for every ticker left unpriced."""

    @property
    def fundamentals_unresolved(self) -> Mapping[str, str]:
        """Ticker -> reason for every ticker left without fundamentals."""


def honesty(
    reports: Iterable[CycleFacts],
    events: Iterable[SimEvent],
    nav: NavHistory,
    *,
    flagged: Iterable[str],
    points: Sequence[LatchPoint],
    params: BreakerParams = DEFAULT_BREAKERS,
    max_halt_streak: int = DEFAULT_MAX_HALT_STREAK,
) -> Honesty:
    """Count drops, rejects, close-outs, breaker days, flattens, cooldowns and outcomes.

    ``points`` are the run's ``latch_points``, for the drawdown latch replay.
    """
    if max_halt_streak < 0:
        raise ValueError(f"max_halt_streak must be >= 0, got {max_halt_streak}")
    reports, events = tuple(reports), tuple(events)
    unpriced: dict[str, set[str]] = {}
    for report in reports:
        for ticker, reason in report.price_unresolved.items():
            unpriced.setdefault(reason, set()).add(ticker)
    rejects: Counter[str] = Counter()
    for event in events:
        if event.kind is SimEventKind.REJECT:
            if event.reason is None:
                raise ValueError(f"reject of {event.ticker} on {event.day} without a reason")
            rejects[event.reason] += 1
    daily, drawdown = breaker_days(nav, points, params=params)
    outcomes = [report.outcome for report in reports]
    streak = longest_halt_streak(outcomes)
    return Honesty(
        price_unresolved={reason: len(unpriced[reason]) for reason in sorted(unpriced)},
        fundamentals_unresolved=len(
            {ticker for report in reports for ticker in report.fundamentals_unresolved}
        ),
        flagged_excluded=len(set(flagged)),
        stopped_trading=len({e.ticker for e in events if e.kind is SimEventKind.DELIST}),
        rejects=dict(sorted(rejects.items())),
        daily_breaker_days=daily,
        drawdown_breaker_days=drawdown,
        outcomes=dict(sorted(Counter(outcome.value for outcome in outcomes).items())),
        max_halt_streak=streak,
        halt_streak_exceeded=streak > max_halt_streak,
        halt_streak_limit=max_halt_streak,
        flatten_count=outcomes.count(CycleOutcome.FLATTENED_BREAKER),
        cooldown_cycles=outcomes.count(CycleOutcome.HALTED_COOLDOWN),
    )
