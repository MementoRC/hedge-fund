"""The G100 window, the fill deadline and the closed-month dates (spec 4.1, 4.3)."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from hedge_fund.engine.allocation.g100_window import (
    closed_month_end,
    delay_weekdays,
    g100_fill_deadline,
    in_g100_window,
    last_weekday,
    month_end_evening,
    month_last_day,
)


def _utc(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


@pytest.mark.parametrize(
    ("at", "inside"),
    [
        pytest.param(_utc(2025, 3, 31, 23, 30), True, id="monday-19:30-edt"),
        pytest.param(_utc(2025, 3, 31, 23, 0), True, id="monday-19:00-edt-boundary"),
        pytest.param(_utc(2025, 3, 31, 22, 59), False, id="monday-18:59-edt"),
        pytest.param(_utc(2025, 4, 1, 12, 30), True, id="tuesday-08:30-edt"),
        pytest.param(_utc(2025, 4, 1, 13, 24), True, id="tuesday-09:24-edt"),
        pytest.param(_utc(2025, 4, 1, 13, 25), False, id="tuesday-09:25-edt-boundary"),
        pytest.param(_utc(2025, 4, 1, 14, 0), False, id="tuesday-10:00-edt"),
        pytest.param(_utc(2025, 3, 29, 23, 30), False, id="saturday-evening"),
        pytest.param(_utc(2025, 3, 30, 12, 0), False, id="sunday-morning"),
        pytest.param(_utc(2025, 3, 31, 0, 30), False, id="utc-monday-is-sunday-in-new-york"),
        pytest.param(_utc(2025, 3, 8, 0, 0), True, id="friday-19:00-est-before-dst"),
        pytest.param(_utc(2025, 3, 7, 23, 30), False, id="friday-18:30-est"),
        pytest.param(_utc(2025, 3, 10, 23, 0), True, id="monday-19:00-edt-after-dst"),
        pytest.param(_utc(2025, 3, 10, 22, 30), False, id="monday-18:30-edt"),
        pytest.param(_utc(2025, 11, 3, 14, 24), True, id="monday-09:24-est-after-dst-ends"),
        pytest.param(_utc(2025, 11, 3, 14, 25), False, id="monday-09:25-est"),
    ],
)
def test_the_window(at: datetime, inside: bool) -> None:
    assert in_g100_window(at) is inside


@pytest.mark.parametrize(
    ("started_at", "deadline"),
    [
        pytest.param(_utc(2025, 3, 31, 23, 30), _utc(2025, 4, 1, 20), id="evening-next-weekday"),
        pytest.param(_utc(2025, 3, 1, 0, 30), _utc(2025, 3, 3, 21), id="friday-evening-to-monday"),
        pytest.param(_utc(2025, 4, 1, 12, 30), _utc(2025, 4, 1, 20), id="morning-same-day"),
        pytest.param(_utc(2026, 1, 1, 0, 30), _utc(2026, 1, 1, 21), id="dec-31-nominal-holiday"),
    ],
)
def test_the_fill_deadline(started_at: datetime, deadline: datetime) -> None:
    assert g100_fill_deadline(started_at) == deadline
    assert g100_fill_deadline(started_at).tzinfo is UTC


def test_no_fill_deadline_inside_09_25_to_19_00_et() -> None:
    with pytest.raises(ValueError, match="inside 09:25-19:00 ET"):
        g100_fill_deadline(_utc(2025, 4, 1, 14, 0))


@pytest.mark.parametrize(
    "function", [in_g100_window, g100_fill_deadline, closed_month_end, month_end_evening]
)
def test_a_naive_instant_raises(function) -> None:
    with pytest.raises(ValueError, match="must be timezone-aware"):
        function(datetime(2025, 3, 31, 19, 30))


@pytest.mark.parametrize(
    ("at", "month_end", "evening"),
    [
        pytest.param(_utc(2025, 3, 31, 23, 30), date(2025, 3, 31), True, id="month-end-evening"),
        pytest.param(_utc(2025, 3, 31, 22, 30), date(2025, 2, 28), False, id="month-end-18:30"),
        pytest.param(_utc(2025, 4, 1, 12, 30), date(2025, 3, 31), False, id="next-morning"),
        pytest.param(_utc(2025, 4, 14, 23, 30), date(2025, 3, 31), False, id="mid-month-evening"),
        pytest.param(_utc(2025, 4, 15, 12, 30), date(2025, 3, 31), False, id="mid-month-morning"),
        pytest.param(_utc(2026, 1, 31, 0, 30), date(2026, 1, 31), True, id="friday-month-end"),
    ],
)
def test_the_closed_month(at: datetime, month_end: date, evening: bool) -> None:
    assert closed_month_end(at) == month_end
    assert month_end_evening(at) is evening


def test_the_last_weekday_and_the_last_day_of_a_month() -> None:
    assert last_weekday(date(2026, 1, 15)) == date(2026, 1, 30)
    assert last_weekday(date(2025, 5, 10)) == date(2025, 5, 30)
    assert last_weekday(date(2025, 3, 3)) == date(2025, 3, 31)
    assert month_last_day(date(2024, 2, 10)) == date(2024, 2, 29)
    assert month_last_day(date(2025, 12, 5)) == date(2025, 12, 31)


@pytest.mark.parametrize(
    ("as_of", "on", "delay"),
    [
        pytest.param(date(2025, 3, 31), date(2025, 3, 31), 0, id="same-day"),
        pytest.param(date(2025, 3, 31), date(2025, 4, 1), 1, id="next-morning"),
        pytest.param(date(2025, 3, 31), date(2025, 4, 14), 10, id="mid-month"),
        pytest.param(date(2026, 1, 30), date(2026, 2, 10), 7, id="spec-example-needs-late"),
        pytest.param(date(2025, 3, 31), date(2025, 3, 30), 0, id="before-as-of"),
    ],
)
def test_the_delay_counts_weekdays_after_as_of(as_of: date, on: date, delay: int) -> None:
    assert delay_weekdays(as_of, on) == delay
