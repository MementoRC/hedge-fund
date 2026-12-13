"""The static-mix backtest on hand-sized price tables."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from hedge_fund.domain.risk import NavPoint
from hedge_fund.engine.allocation.backtest import (
    Trade,
    WeightRule,
    annual_turnover,
    first_signal_day,
    month_ends,
    price_nav,
    simulate,
)

JAN = ["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02"]
GAP = ["2024-01-31", "2024-02-01", "2024-02-29", "2024-03-01"]
HALF = WeightRule("HALF", 0, lambda history: np.array([0.5, 0.5]))
START = date(2024, 1, 1)


def _bars(days, a_open, a_close):
    index = pd.DatetimeIndex(days)
    flat = [50.0] * len(days)
    opens = pd.DataFrame({"A": a_open, "B": flat}, index=index)
    closes = pd.DataFrame({"A": a_close, "B": flat}, index=index)
    return opens, closes


def test_month_ends_are_the_last_trading_day_of_each_month():
    index = pd.DatetimeIndex(["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-29", "2024-03-01"])

    assert month_ends(index) == [1, 3, 4]


def test_the_first_fill_is_at_the_next_open_and_costs_one_unit_of_turnover():
    opens, closes = _bars(JAN, [100.0, 100.0, 105.0, 120.0], [100.0, 100.0, 110.0, 121.0])

    run = simulate(opens, closes, HALF, start=START)

    half = 0.5 * (1 - 0.0005)
    assert [p.date for p in run.nav] == [date(2024, 1, 31), date(2024, 2, 1), date(2024, 2, 2)]
    assert [p.nav for p in run.nav] == pytest.approx(
        [1.0, half * 110 / 105 + half, half * 121 / 105 + half]
    )
    assert run.trades == (Trade(date(2024, 2, 1), 1.0),)
    assert run.name == "HALF"


def test_a_rebalance_trades_the_drift_after_the_overnight_gap():
    opens, closes = _bars(GAP, [100.0, 100.0, 200.0, 210.0], [100.0, 100.0, 200.0, 220.0])

    run = simulate(opens, closes, HALF, start=START)

    a = 0.9995 * 210 / 200  # A's value at the 2024-03-01 open
    total = a + 0.49975
    turnover = abs(0.5 - a / total)
    after = total * (1 - 0.0005 * turnover)
    assert [p.nav for p in run.nav] == pytest.approx(
        [1.0, 0.9995, 1.49925, after * 0.5 * 220 / 210 + after * 0.5]
    )
    assert [t.day for t in run.trades] == [date(2024, 2, 1), date(2024, 3, 1)]
    assert run.trades[1].turnover == pytest.approx(turnover)


def test_buy_and_hold_trades_once():
    opens, closes = _bars(GAP, [100.0, 100.0, 200.0, 210.0], [100.0, 100.0, 200.0, 220.0])
    hold = WeightRule("HOLD", 0, HALF.weights, rebalance=False)

    run = simulate(opens, closes, hold, start=START)

    assert len(run.trades) == 1
    assert run.nav[-1].nav == pytest.approx(0.49975 * 2.2 + 0.49975)


def test_a_rule_sees_returns_up_to_the_signal_close_and_waits_for_its_lookback():
    opens, closes = _bars(GAP, [100.0, 100.0, 200.0, 210.0], [100.0, 100.0, 200.0, 220.0])
    seen = []

    def record(history):
        seen.append(history.tolist())
        return np.array([0.5, 0.5])

    run = simulate(opens, closes, WeightRule("REC", 2, record), start=START)

    assert seen == [[[0.0, 0.0], [1.0, 0.0]]]  # returns into 2024-02-01 and 2024-02-29
    assert run.nav[0] == NavPoint(date(2024, 2, 29), 1.0)


def test_no_signal_before_start():
    opens, closes = _bars(GAP, [100.0] * 4, [100.0] * 4)

    run = simulate(opens, closes, HALF, start=date(2024, 2, 1))

    assert run.trades == (Trade(date(2024, 3, 1), 1.0),)


def test_a_rule_with_no_tradable_month_end_raises():
    opens, closes = _bars(GAP, [100.0] * 4, [100.0] * 4)

    with pytest.raises(ValueError, match="HALF: no month-end on or after 2024-03-01"):
        simulate(opens, closes, HALF, start=date(2024, 3, 1))


def test_a_missing_price_fails_loudly():
    opens, closes = _bars(GAP, [100.0] * 4, [100.0, np.nan, 200.0, 220.0])

    with pytest.raises(ValueError, match="missing or non-positive price: A on 2024-02-01"):
        simulate(opens, closes, HALF, start=START)


def test_opens_and_closes_must_line_up():
    opens, closes = _bars(GAP, [100.0] * 4, [100.0] * 4)

    with pytest.raises(ValueError, match="share dates and tickers"):
        simulate(opens, closes.rename(columns={"B": "C"}), HALF, start=START)


@pytest.mark.parametrize("weights", [[0.7, 0.7], [1.5, -0.5], [1.0]])
def test_invalid_weights_raise(weights):
    opens, closes = _bars(GAP, [100.0] * 4, [100.0] * 4)
    bad = WeightRule("BAD", 0, lambda history: np.array(weights))

    with pytest.raises(ValueError, match="BAD: weights must be 2 long-only values summing to 1"):
        simulate(opens, closes, bad, start=START)


def test_first_signal_day_needs_the_lookback_and_a_next_open():
    index = pd.DatetimeIndex(GAP)

    assert first_signal_day(index, 1) == date(2024, 2, 29)
    with pytest.raises(ValueError, match="no month-end has 3 returns"):
        first_signal_day(index, 3)


def test_price_nav_rebases_at_start():
    series = pd.Series([50.0, 40.0, 44.0, 48.0], index=pd.DatetimeIndex(JAN))

    assert price_nav(series, date(2024, 1, 31)) == (
        NavPoint(date(2024, 1, 31), 1.0),
        NavPoint(date(2024, 2, 1), 1.1),
        NavPoint(date(2024, 2, 2), 1.2),
    )


def test_annual_turnover_sums_the_window_per_year():
    trades = (
        Trade(date(2023, 12, 29), 9.0),
        Trade(date(2024, 1, 2), 1.0),
        Trade(date(2024, 7, 1), 0.5),
        Trade(date(2025, 1, 2), 9.0),
    )

    turnover = annual_turnover(trades, date(2024, 1, 1), date(2024, 12, 31))

    assert turnover == pytest.approx(1.5 / (365 / 365.25))


def test_weights_never_see_the_day_after_the_signal_close():
    # A jumps on 2024-02-01 (the fill day). A rule seeing that return would see 3 rows.
    opens, closes = _bars(GAP, [100.0, 100.0, 200.0, 210.0], [100.0, 100.0, 200.0, 220.0])
    lengths = []

    def record(history):
        lengths.append(len(history))
        return np.array([0.5, 0.5])

    simulate(opens, closes, WeightRule("REC", 0, record), start=START)

    # signals on 01-31 (position 0, 0 returns) and 02-29 (position 2, 2 returns)
    assert lengths == [0, 2]
