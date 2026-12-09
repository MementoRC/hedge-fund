"""The G100 submission window, its fill deadline and the closed-month dates (spec 4.1, 4.3).

Pure: instants are passed in. New York wall time via ``MARKET_TZ`` (DST-aware); there is no
holiday calendar, so the deadline is nominal around a weekday holiday.
``engine/execution/window.py`` (the stock cycle's window) is not changed.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta

from hedge_fund.engine.execution.window import MARKET_TZ
from hedge_fund.engine.ledger.deadline import FILL_CUTOFF, fill_deadline

EVENING_START = time(19, 0)  # OPG orders sent from 19:00 ET queue for the next open
MORNING_END = time(9, 25)  # a 3-minute margin before Alpaca's 09:28 ET OPG cut-off

_SATURDAY = 5


def in_g100_window(at: datetime) -> bool:
    """True on a weekday (New York) at or after 19:00 or before 09:25. ValueError if naive."""
    local = _local(at, "at")
    return local.weekday() < _SATURDAY and (
        local.time() >= EVENING_START or local.time() < MORNING_END
    )


def g100_fill_deadline(started_at: datetime) -> datetime:
    """16:00 New York of the auction day, in UTC.

    ``fill_deadline(started_at)`` for an evening start (>= 19:00), 16:00 of the start's own
    New York date for a morning start (< 09:25). ValueError inside 09:25-19:00 or if naive.
    """
    local = _local(started_at, "started_at")
    if local.time() >= EVENING_START:
        return fill_deadline(started_at)
    if local.time() < MORNING_END:
        return datetime.combine(local.date(), FILL_CUTOFF, tzinfo=MARKET_TZ).astimezone(UTC)
    raise ValueError(f"{local:%H:%M} ET is inside 09:25-19:00 ET: no G100 order is sent then")


def month_end_evening(at: datetime) -> bool:
    """True at or after 19:00 New York on the last weekday of the New York month."""
    local = _local(at, "at")
    return local.date() == last_weekday(local.date()) and local.time() >= EVENING_START


def closed_month_end(at: datetime) -> date:
    """The last calendar day of the closed month M: this month on its month-end evening,
    otherwise the previous month."""
    local = _local(at, "at")
    if month_end_evening(at):
        return month_last_day(local.date())
    return local.date().replace(day=1) - timedelta(days=1)


def last_weekday(day: date) -> date:
    """The last Monday-to-Friday date of ``day``'s month."""
    last = month_last_day(day)
    while last.weekday() >= _SATURDAY:
        last -= timedelta(days=1)
    return last


def month_last_day(day: date) -> date:
    """The last calendar day of ``day``'s month."""
    first_of_next = (day.replace(day=28) + timedelta(days=4)).replace(day=1)
    return first_of_next - timedelta(days=1)


def delay_weekdays(as_of: date, on: date) -> int:
    """Weekdays after ``as_of`` up to and including ``on`` (``as_of`` exclusive)."""
    count = 0
    day = as_of + timedelta(days=1)
    while day <= on:
        count += day.weekday() < _SATURDAY
        day += timedelta(days=1)
    return count


def _local(at: datetime, name: str) -> datetime:
    if at.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware, got {at!r}")
    return at.astimezone(MARKET_TZ)
