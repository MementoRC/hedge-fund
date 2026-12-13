"""Monthly-rebalance backtest of a weight rule on daily opens and closes (spec section 3). Pure.

Weights use the returns up to a month-end close t and fill at the next open. Cost is ``cost``
per unit of turnover, turnover being sum |w_new - w_drifted| / 2 with cash as a leg, so the
first fill out of cash is one unit. Long-only, fully invested, no leverage. A missing or
non-positive price is an error, never filled.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from hedge_fund.domain.risk import NavHistory, NavPoint
from hedge_fund.engine.allocation.mix_metrics import DAYS_PER_YEAR

COST_PER_TURNOVER = 0.0005  # 5 bps
_WEIGHT_TOLERANCE = 1e-9

Weights = Callable[[NDArray[np.float64]], NDArray[np.float64]]


@dataclass(frozen=True)
class WeightRule:
    """Target weights from the days x assets returns up to the signal close.

    ``lookback`` is the number of return rows the rule needs (0 for fixed weights);
    ``rebalance=False`` trades once, at the first signal (buy-and-hold).
    """

    name: str
    lookback: int
    weights: Weights
    rebalance: bool = True


@dataclass(frozen=True)
class Trade:
    day: date
    turnover: float


@dataclass(frozen=True)
class MixRun:
    """``nav`` is 1.0 at the first signal's close, then marked at every close after it."""

    name: str
    nav: NavHistory
    trades: tuple[Trade, ...]


def month_ends(index: pd.DatetimeIndex) -> list[int]:
    """Positions of the last trading day of each calendar month in ``index``."""
    months = index.to_period("M")
    return [i for i in range(len(index)) if i + 1 == len(index) or months[i] != months[i + 1]]


def first_signal_day(index: pd.DatetimeIndex, lookback: int) -> date:
    """The first month-end close with ``lookback`` daily returns behind it and a next open."""
    for i in month_ends(index):
        if lookback <= i < len(index) - 1:
            stamp = index[i]
            return date(stamp.year, stamp.month, stamp.day)
    raise ValueError(f"no month-end has {lookback} returns behind it and a next open")


def simulate(
    opens: pd.DataFrame,
    closes: pd.DataFrame,
    rule: WeightRule,
    *,
    start: date,
    cost: float = COST_PER_TURNOVER,
) -> MixRun:
    """Run ``rule`` from its first tradable month-end on or after ``start``."""
    open_px, close_px = _prices(opens, closes)
    days: list[date] = [stamp.date() for stamp in closes.index]
    returns = np.asarray(close_px[1:] / close_px[:-1] - 1, dtype=np.float64)
    signals = [
        i
        for i in month_ends(closes.index)
        if days[i] >= start and rule.lookback <= i < len(days) - 1
    ]
    if not signals:
        raise ValueError(f"{rule.name}: no month-end on or after {start} can be traded")
    if not rule.rebalance:
        signals = signals[:1]
    fills = {i + 1 for i in signals}
    values: NDArray[Any] = np.zeros(close_px.shape[1])
    cash = 1.0
    nav = [NavPoint(days[signals[0]], 1.0)]
    trades: list[Trade] = []
    for i in range(signals[0] + 1, len(days)):
        if i in fills:
            target = _checked(rule, rule.weights(returns[: i - 1]), len(values))
            values = values * open_px[i] / close_px[i - 1]
            total = float(values.sum()) + cash
            drifted = np.append(values, cash) / total
            turnover = float(np.abs(np.append(target, 0.0) - drifted).sum()) / 2
            values = total * (1 - cost * turnover) * target * close_px[i] / open_px[i]
            cash = 0.0
            trades.append(Trade(days[i], turnover))
        else:
            values = values * close_px[i] / close_px[i - 1]
        nav.append(NavPoint(days[i], float(values.sum()) + cash))
    return MixRun(rule.name, tuple(nav), tuple(trades))


def price_nav(closes: pd.Series, start: date) -> NavHistory:
    """A price series from ``start`` on, as a curve that is 1.0 on ``start``."""
    window = closes.loc[closes.index >= pd.Timestamp(start)]
    base = float(window.iloc[0])
    return tuple(NavPoint(stamp.date(), float(value) / base) for stamp, value in window.items())


def annual_turnover(trades: Sequence[Trade], start: date, end: date) -> float:
    """Turnover summed over the trades dated start..end, per year of that window."""
    total = sum(trade.turnover for trade in trades if start <= trade.day <= end)
    return total / ((end - start).days / DAYS_PER_YEAR)


def _prices(
    opens: pd.DataFrame, closes: pd.DataFrame
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if not (opens.index.equals(closes.index) and list(opens.columns) == list(closes.columns)):
        raise ValueError("opens and closes must share dates and tickers")
    open_px: NDArray[np.float64] = opens.to_numpy(dtype=np.float64)
    close_px: NDArray[np.float64] = closes.to_numpy(dtype=np.float64)
    good = np.isfinite(open_px) & np.isfinite(close_px) & (open_px > 0) & (close_px > 0)
    if not good.all():
        row, col = np.argwhere(~good)[0]
        raise ValueError(
            f"missing or non-positive price: {closes.columns[col]} on {closes.index[row].date()}"
        )
    return open_px, close_px


def _checked(rule: WeightRule, weights: NDArray[np.float64], n: int) -> NDArray[np.float64]:
    target = np.asarray(weights, dtype=np.float64)
    valid = target.shape == (n,) and bool(np.all(target >= 0))
    if not valid or abs(float(target.sum()) - 1) > _WEIGHT_TOLERANCE:
        raise ValueError(
            f"{rule.name}: weights must be {n} long-only values summing to 1, got {target}"
        )
    return target
