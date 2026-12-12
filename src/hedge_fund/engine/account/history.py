"""Fold account snapshots into a NAV history (latest read per date) and latch points (lowest).

Pure: no I/O, no clock. ``services/account.py`` reads the snapshots from a SnapshotStore.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, datetime

from hedge_fund.domain.account import AccountSnapshot
from hedge_fund.domain.risk import LatchPoint, NavHistory, NavPoint
from hedge_fund.engine.account.validate import validate_snapshot


def nav_history(snapshots: Iterable[AccountSnapshot], *, as_of: date) -> NavHistory:
    """One ``NavPoint(date, equity)`` per snapshot date on or before ``as_of``, ascending.

    Every snapshot passes ``validate_snapshot`` first, later-dated ones included, so garbage
    from a store fails closed. Within a date the greatest ``observed_at`` wins. Two
    snapshots of one date with equal ``observed_at`` and different content raise
    ValueError; identical ones collapse. The result does not depend on input order and
    passes ``validate_nav``; it is ``()`` when nothing is dated on or before ``as_of``.
    """
    return tuple(
        NavPoint(date=day, nav=reads[-1].equity) for day, reads in _reads(snapshots, as_of)
    )


def latch_points(snapshots: Iterable[AccountSnapshot], *, as_of: date) -> tuple[LatchPoint, ...]:
    """One ``LatchPoint(date, equity, is_flat)`` per snapshot date on or before ``as_of``.

    The same fold as ``nav_history`` (same validation, dates and conflict rule), but
    conservative: the NAV is the LOWEST equity among the date's reads, so a later same-date
    read with higher equity (a paper top-up) cannot erase a trip or a terminal drawdown the
    replay would otherwise record. ``is_flat`` is the latest read's: it holds no position
    (``validate_snapshot`` already rejects a zero-share holding).
    """
    return tuple(
        LatchPoint(date=day, nav=min(read.equity for read in reads), is_flat=not reads[-1].holdings)
        for day, reads in _reads(snapshots, as_of)
    )


def since_reset(
    snapshots: Iterable[AccountSnapshot], reset: date | None, *, as_of: date
) -> tuple[AccountSnapshot, ...]:
    """The snapshots a breaker replay starts from after a human reset dated ``reset``.

    A reset on or before ``as_of`` drops every snapshot dated before it, so the all-time high,
    the peak and the terminal flag all restart from the reset date. No reset, or one dated
    after ``as_of`` (not in force yet), keeps every snapshot.
    """
    kept = tuple(snapshots)
    if reset is None or reset > as_of:
        return kept
    return tuple(snapshot for snapshot in kept if snapshot.as_of >= reset)


def _reads(
    snapshots: Iterable[AccountSnapshot], as_of: date
) -> list[tuple[date, list[AccountSnapshot]]]:
    """(date, its reads by ascending ``observed_at``) per date on or before ``as_of``."""
    by_date: dict[date, dict[datetime, AccountSnapshot]] = {}
    for snapshot in snapshots:
        validate_snapshot(snapshot)
        if snapshot.as_of > as_of:
            continue
        reads = by_date.setdefault(snapshot.as_of, {})
        seen = reads.setdefault(snapshot.observed_at, snapshot)
        if seen != snapshot:
            raise ValueError(
                f"two different snapshots for {snapshot.as_of} observed at "
                f"{snapshot.observed_at.isoformat()}"
            )
    return [
        (day, [reads[observed] for observed in sorted(reads)])
        for day, reads in sorted(by_date.items())
    ]
