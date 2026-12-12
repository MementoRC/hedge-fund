"""The G100 book's constants and statuses (spec 3.1, 4.2, 5, 9)."""

from __future__ import annotations

from hedge_fund.domain.g100 import (
    G100_KEY_ID_ENV,
    G100_SECRET_KEY_ENV,
    G100_TICKERS,
    LATE_AFTER_WEEKDAYS,
    MAX_ORDER_WEIGHT,
    MAX_PRICE_WEIGHT,
    MIN_EQUITY_USD,
    MIN_ORDER_USD,
    MIN_TRACKED_POINTS,
    SKIPPED_MIN_ORDER,
    TARGETS,
    TRACKED_WITHIN_WEEKDAYS,
    WEIGHT_TOLERANCE,
    Approval,
    G100Status,
)
from hedge_fund.domain.orders import SKIPPED_ROUNDS_TO_ZERO


def test_the_targets_are_the_four_tickers_at_25_percent_in_column_order() -> None:
    assert tuple(TARGETS) == G100_TICKERS == ("SPY", "TLT", "GLD", "SHY")
    assert set(TARGETS.values()) == {0.25}


def test_the_guard_and_floor_constants_are_the_spec_defaults() -> None:
    assert (MIN_ORDER_USD, MIN_EQUITY_USD) == (100.0, 50_000.0)
    assert (WEIGHT_TOLERANCE, MAX_ORDER_WEIGHT, MAX_PRICE_WEIGHT) == (0.02, 0.30, 0.01)
    assert (LATE_AFTER_WEEKDAYS, TRACKED_WITHIN_WEEKDAYS, MIN_TRACKED_POINTS) == (3, 1, 6)


def test_the_skip_reasons_are_distinct() -> None:
    assert SKIPPED_MIN_ORDER == "below-min-order"
    assert SKIPPED_MIN_ORDER != SKIPPED_ROUNDS_TO_ZERO


def test_every_report_status_of_the_spec_exists() -> None:
    assert {status.name for status in G100Status} == {
        "SUBMITTED",
        "NO_TRADES",
        "DECLINED",
        "VETOED",
        "DRY_RUN",
        "ERROR",
        "INTERRUPTED",
        "WINDOW_CLOSED",
        "NO_TTY",
        "PRICE_TOO_HIGH_FOR_FLOOR",
    }
    assert {approval.value for approval in Approval} == {"approved", "declined", "not-asked"}


def test_the_keys_come_from_the_g100_pair_only() -> None:
    assert (G100_KEY_ID_ENV, G100_SECRET_KEY_ENV) == (
        "G100_APCA_API_KEY_ID",
        "G100_APCA_API_SECRET_KEY",
    )
