"""Risk engine types: NAV history, the drawdown latch, limit violations, risk breakdown and the veto verdict."""

from __future__ import annotations

import datetime
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum


@dataclass(frozen=True)
class NavPoint:
    """Net asset value of the book: account equity observed on ``date`` (not a close)."""

    date: datetime.date
    nav: float


NavHistory = tuple[NavPoint, ...]
"""Ascending unique dates with ``nav > 0``; checked by ``engine.risk.breakers.validate_nav``."""


class LatchStatus(StrEnum):
    """The drawdown latch: ARMED trades normally; LATCHED flattens, then cools down."""

    ARMED = "armed"
    LATCHED = "latched"


@dataclass(frozen=True)
class LatchPoint:
    """One dated NAV for the drawdown latch; ``is_flat`` is True when the book holds nothing."""

    date: datetime.date
    nav: float
    is_flat: bool


@dataclass(frozen=True)
class LatchState:
    """The drawdown latch after a replay of LatchPoints (``engine.risk.breakers``).

    ``peak`` is the peak since the last re-arm (None only for an empty replay). ``trip_date``
    and ``flat_date`` belong to the latest trip: the trip date, and the first flat point
    strictly after it (None until there is one). ``rearm_date`` is the latest re-arm (None
    before the first). While LATCHED, ``trip_date`` is always set.

    ``hwm`` is the all-time high NAV, never re-based at a re-arm (None on a latch that predates
    it, which reads as ``peak``; excluded from equality so a state compares by its trip
    history). ``terminal`` is set once the drawdown from ``hwm`` reaches the total cap: the
    latch then stays LATCHED for good (status stays LATCHED so the flatten and cooldown paths
    apply unchanged) and only a human reset clears it.
    """

    status: LatchStatus
    trip_date: datetime.date | None
    flat_date: datetime.date | None
    peak: float | None
    rearm_date: datetime.date | None
    hwm: float | None = field(default=None, compare=False)
    terminal: bool = False


@dataclass(frozen=True)
class Violation:
    """One failed check: ``observed`` is the value compared against ``limit``.

    ``check`` is the check id (``gross``, ``name:<T>``, ``unassessable:<T>``, ...). An
    ``unassessable`` violation has ``observed = limit = nan``.
    """

    check: str
    observed: float
    limit: float
    detail: str


@dataclass(frozen=True)
class RiskBreakdown:
    """Annualised ex-ante factor-model risk of the assessable names of a book.

    ``by_factor`` holds variance contributions (they sum to the factor variance, ``factor_vol ** 2`` up to the roundoff clamp) and
    ``by_name`` shares of total variance (they sum to 1; a hedge can be negative), keyed by
    ticker in sorted order. ``unassessed`` lists the sorted book tickers left out. A book
    with nothing assessable is all zeros with empty mappings.
    """

    total_vol: float
    factor_vol: float
    specific_vol: float
    factor_share: float
    by_factor: Mapping[str, float]
    by_name: Mapping[str, float]
    unassessed: tuple[str, ...]


@dataclass(frozen=True)
class RiskFit:
    """What the pre-check scale-down did to a proposed book.

    ``scale`` is the uniform factor applied to the whole book for ``vol`` (1.0 when none);
    ``clipped`` lists the sorted tickers shrunk for ``name_risk``. ``fits`` is True when
    the adjusted book then clears every limit the risk check enforces.
    """

    scale: float
    clipped: tuple[str, ...]
    fits: bool


@dataclass(frozen=True)
class BreakerState:
    """Circuit breakers at the latest NAV point; ``daily_loss`` is the signed last return.

    ``drawdown`` is measured from the drawdown latch's peak (the peak since its last re-arm),
    and ``drawdown_tripped`` is True while the latch is LATCHED. ``terminal`` is True when that
    latch is terminal (the total drawdown cap was reached): it never re-arms by itself.
    """

    daily_loss: float
    drawdown: float
    daily_tripped: bool
    drawdown_tripped: bool
    terminal: bool = False


@dataclass(frozen=True)
class RiskVerdict:
    """Whole-book decision: ``approved = not violations and not halt``.

    ``violations`` are sorted by ``(check, detail)``; ``halt`` is set when a breaker tripped.
    """

    as_of: datetime.date
    approved: bool
    halt: bool
    violations: tuple[Violation, ...]
    breakdown: RiskBreakdown
    breakers: BreakerState
