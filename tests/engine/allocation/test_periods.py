"""Research / validation / holdout windows and the holdout seal (spec section 5)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from hedge_fund.domain.risk import NavPoint
from hedge_fund.engine.allocation import periods
from hedge_fund.engine.allocation.periods import (
    HOLDOUT_START,
    HoldoutSealedError,
    Period,
    Window,
    nav_window,
    visible,
    window,
)

FRAME = pd.DataFrame({"SPY": 1.0}, index=pd.bdate_range("2018-12-27", "2023-01-05"))
DAILY = pd.DataFrame({"SPY": 1.0}, index=pd.date_range("2022-12-29", "2023-01-03"))


def test_the_research_and_validation_windows():
    assert window(Period.RESEARCH) == Window(date(2005, 1, 1), date(2018, 12, 31))
    assert window(Period.VALIDATION) == Window(date(2019, 1, 1), date(2022, 12, 31))


def test_the_period_table_is_private_and_used_only_inside_periods_py():
    assert not hasattr(periods, "WINDOWS")
    assert hasattr(periods, "_WINDOWS")
    src = Path(periods.__file__).parents[2]
    users = [
        path.relative_to(src).as_posix()
        for path in src.rglob("*.py")
        if "WINDOWS" in path.read_text(encoding="utf-8")
    ]
    assert users == ["engine/allocation/periods.py"]


def test_the_holdout_is_sealed_by_default():
    with pytest.raises(HoldoutSealedError, match="sealed"):
        window(Period.HOLDOUT)


def test_the_unseal_flag_opens_the_holdout():
    assert window(Period.HOLDOUT, unseal_holdout=True) == Window(date(2023, 1, 1), None)


def test_the_last_allowed_day_is_2022_12_31_and_the_holdout_starts_2023_01_01():
    last_validation = window(Period.VALIDATION).end

    assert last_validation == date(2022, 12, 31)
    assert date(2023, 1, 1) == HOLDOUT_START
    assert last_validation < HOLDOUT_START


def test_a_period_sees_its_history_up_to_its_end():
    seen = visible(FRAME, Period.VALIDATION, latest=date(2023, 1, 5))

    assert seen.index[0] == pd.Timestamp("2018-12-27")
    assert seen.index[-1] == pd.Timestamp("2022-12-30")


def test_validation_includes_2022_12_31_and_excludes_2023_01_01():
    seen = visible(DAILY, Period.VALIDATION, latest=date(2023, 1, 3))

    assert seen.index[-1] == pd.Timestamp("2022-12-31")
    assert pd.Timestamp("2023-01-01") not in seen.index


def test_the_unsealed_holdout_sees_up_to_latest():
    seen = visible(FRAME, Period.HOLDOUT, latest=date(2023, 1, 4), unseal_holdout=True)

    assert seen.index[-1] == pd.Timestamp("2023-01-04")


def test_a_sealed_holdout_shows_nothing():
    with pytest.raises(HoldoutSealedError):
        visible(FRAME, Period.HOLDOUT, latest=date(2023, 1, 5))


def test_nav_window_keeps_the_last_point_before_start_as_the_base():
    nav = tuple(NavPoint(date(2018, 12, d), float(d)) for d in (27, 28, 31)) + (
        NavPoint(date(2019, 1, 2), 32.0),
        NavPoint(date(2019, 1, 3), 33.0),
    )

    assert nav_window(nav, date(2019, 1, 1), date(2019, 1, 2)) == (nav[2], nav[3])
    assert nav_window(nav, date(2018, 1, 1), date(2018, 12, 28)) == nav[:2]
