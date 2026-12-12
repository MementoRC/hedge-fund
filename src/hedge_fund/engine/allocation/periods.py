"""Research / validation / holdout periods and the holdout seal (spec section 5). Pure."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from enum import StrEnum

import pandas as pd

from hedge_fund.domain.risk import NavHistory

DATA_START = date(2005, 1, 1)
HOLDOUT_START = date(2023, 1, 1)


class Period(StrEnum):
    RESEARCH = "research"
    VALIDATION = "validation"
    HOLDOUT = "holdout"


class HoldoutSealedError(Exception):
    """The holdout was requested without the explicit unseal flag."""


@dataclass(frozen=True)
class Window:
    """Inclusive dates; ``end`` None means up to the latest data (the holdout)."""

    start: date
    end: date | None


_WINDOWS: Mapping[Period, Window] = {
    Period.RESEARCH: Window(DATA_START, date(2018, 12, 31)),
    Period.VALIDATION: Window(date(2019, 1, 1), date(2022, 12, 31)),
    Period.HOLDOUT: Window(HOLDOUT_START, None),
}


def window(period: Period, *, unseal_holdout: bool = False) -> Window:
    """The period's window; HoldoutSealedError for the holdout unless ``unseal_holdout``."""
    if period is Period.HOLDOUT and not unseal_holdout:
        raise HoldoutSealedError(
            f"the holdout ({HOLDOUT_START} onward) is sealed: open it once, after a validation "
            "pass and the owner's go-ahead, with the unseal flag"
        )
    return _WINDOWS[period]


def visible(
    frame: pd.DataFrame, period: Period, *, latest: date, unseal_holdout: bool = False
) -> pd.DataFrame:
    """The rows a run of ``period`` may see: all history up to the period's end (``latest``
    for the holdout). Raises HoldoutSealedError like ``window``."""
    span = window(period, unseal_holdout=unseal_holdout)
    end = latest if span.end is None else span.end
    return frame.loc[frame.index <= pd.Timestamp(end)]


def nav_window(nav: NavHistory, start: date, end: date) -> NavHistory:
    """Points dated start..end, plus the last point before ``start`` as the first base."""
    before = [point for point in nav if point.date < start]
    inside = [point for point in nav if start <= point.date <= end]
    return tuple(before[-1:] + inside)
