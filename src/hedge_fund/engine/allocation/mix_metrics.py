"""Return-per-risk metrics of a NAV curve against a risk-free curve (spec section 8). Pure."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from hedge_fund.domain.risk import NavHistory
from hedge_fund.engine.backtest.metrics import daily_returns, max_drawdown
from hedge_fund.engine.factors.definitions import TRADING_DAYS

DAYS_PER_YEAR = 365.25


@dataclass(frozen=True)
class MixMetrics:
    """CAGR, Sharpe, Sortino, max drawdown and Calmar of one curve.

    ``sharpe`` is 0.0 when the excess return has no variance (a pure risk-free stream);
    ``sortino`` is None when no day is below the risk-free return; ``calmar`` is None when
    the curve never draws down.
    """

    cagr: float
    sharpe: float
    sortino: float | None
    max_drawdown: float
    calmar: float | None


def excess_returns(nav: NavHistory, rf: NavHistory) -> NDArray[np.float64]:
    """Daily simple returns of ``nav`` minus those of ``rf``; both must share their dates."""
    if [point.date for point in nav] != [point.date for point in rf]:
        raise ValueError("the curve and the risk-free curve must have the same dates")
    ours = np.asarray(daily_returns(nav), dtype=np.float64)
    theirs = np.asarray(daily_returns(rf), dtype=np.float64)
    return np.asarray(ours - theirs, dtype=np.float64)


def mix_metrics(nav: NavHistory, rf: NavHistory) -> MixMetrics:
    """Spec section 8: calendar-day CAGR, Sharpe and Sortino of returns in excess of ``rf``
    (sqrt(252) annualised, Sharpe with ddof=1), max drawdown and Calmar."""
    excess = excess_returns(nav, rf)
    days = (nav[-1].date - nav[0].date).days
    cagr = (nav[-1].nav / nav[0].nav) ** (DAYS_PER_YEAR / days) - 1
    mean = float(np.mean(excess))
    std = float(np.std(excess, ddof=1))
    downside = math.sqrt(float(np.mean(np.minimum(excess, 0.0) ** 2)))
    drawdown = max_drawdown(nav)
    root = math.sqrt(TRADING_DAYS)
    return MixMetrics(
        cagr=cagr,
        sharpe=root * mean / std if std > 0 else 0.0,
        sortino=root * mean / downside if downside > 0 else None,
        max_drawdown=drawdown,
        calmar=cagr / drawdown if drawdown > 0 else None,
    )
