"""G100 tracking: the paper book against a simulated G100 over the same dates (spec 4.4). Pure.

The paper NAV series is ``pre_trade_equity`` from the G100 reports; the simulated series is
``backtest.simulate`` with G100_PAPER over price-only bars, 1.0 at the inception close.
Monitoring only: nothing here acts.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from itertools import pairwise
from typing import NamedTuple

import numpy as np

from hedge_fund.domain.execution import SubmitStatus
from hedge_fund.domain.g100 import (
    G100_TICKERS,
    MIN_TRACKED_POINTS,
    TARGETS,
    G100Report,
    G100Status,
    G100Tracking,
)
from hedge_fund.domain.ledger import Fill
from hedge_fund.domain.orders import Holding, OrderAction
from hedge_fund.engine.allocation.backtest import WeightRule

MONTHS_PER_YEAR = 12

_WEIGHTS = np.array([TARGETS[ticker] for ticker in G100_TICKERS], dtype=np.float64)
G100_PAPER = WeightRule("G100-PAPER", 0, lambda _history: _WEIGHTS.copy())
"""G100 over the four columns SPY, TLT, GLD, SHY (in that order), rebalanced monthly."""

_NAV_STATUSES = frozenset({G100Status.SUBMITTED, G100Status.NO_TRADES, G100Status.DECLINED})
_ACKNOWLEDGED = frozenset({SubmitStatus.ACCEPTED, SubmitStatus.DUPLICATE})
_BUY_SIDE = frozenset({OrderAction.BUY, OrderAction.BUY_TO_COVER})


class NavPair(NamedTuple):
    """The paper and simulated NAV (both in dollars) on one tracked as_of."""

    as_of: date
    paper: float
    sim: float


def inception(reports: Iterable[G100Report]) -> tuple[date, float] | None:
    """(as_of, pre_trade_equity) of the earliest non-dry-run report, by ``started_at``, with an
    ACCEPTED or DUPLICATE leg and ``tracking_excluded`` false; None before there is one."""
    for report in sorted(reports, key=lambda item: item.started_at):
        acknowledged = any(leg.status in _ACKNOWLEDGED for leg in report.orders)
        if report.dry_run or report.tracking_excluded or not acknowledged:
            continue
        if report.as_of is not None and report.pre_trade_equity is not None:
            return report.as_of, report.pre_trade_equity
    return None


def nav_points(reports: Iterable[G100Report]) -> dict[date, float]:
    """The paper NAV, one point per as_of: ``pre_trade_equity`` of the latest non-dry-run
    SUBMITTED, NO_TRADES or DECLINED report for it that is not ``tracking_excluded``."""
    points: dict[date, float] = {}
    for report in sorted(reports, key=lambda item: item.started_at):
        counted = report.status in _NAV_STATUSES and not report.dry_run
        if not counted or report.tracking_excluded:
            continue
        if report.as_of is not None and report.pre_trade_equity is not None:
            points[report.as_of] = report.pre_trade_equity
    return points


def tracking_error(pairs: Sequence[NavPair]) -> float | None:
    """``std(ddof=1)`` of the month-to-month changes of ``log(paper / sim)`` x sqrt(12).

    Changes are taken between consecutive calendar months only: a gap breaks the pair and is
    skipped, never interpolated. None below MIN_TRACKED_POINTS points or two changes.
    """
    if len(pairs) < MIN_TRACKED_POINTS:
        return None
    changes = [
        _log_ratio(later) - _log_ratio(earlier)
        for earlier, later in pairwise(sorted(pairs))
        if _month(later.as_of) - _month(earlier.as_of) == 1
    ]
    if len(changes) < 2:
        return None
    return float(np.std(changes, ddof=1)) * math.sqrt(MONTHS_PER_YEAR)


def weight_drift(
    holdings: Sequence[Holding], prices: Mapping[str, float], equity: float
) -> dict[str, float]:
    """Per G100 ticker: holding value at ``prices`` / ``equity`` minus its target (pre-trade)."""
    _require_positive(equity, "equity")
    _require_prices(prices)
    held: dict[str, int] = {}
    for holding in holdings:
        held[holding.ticker] = held.get(holding.ticker, 0) + holding.shares
    return {
        ticker: held.get(ticker, 0) * prices[ticker] / equity - TARGETS[ticker]
        for ticker in G100_TICKERS
    }


def cash(holdings: Sequence[Holding], prices: Mapping[str, float], equity: float) -> float:
    """``equity`` minus shares x price over the holdings priced in ``prices`` (spec 4.5)."""
    _require_positive(equity, "equity")
    _require_prices(prices)
    return equity - sum(
        holding.shares * prices[holding.ticker] for holding in holdings if holding.ticker in prices
    )


def slippage(fill: Fill, ref_price: float) -> float:
    """``side_sign x (avg_price / ref_price - 1)``: +1 buy, -1 sell. ValueError for a zero fill."""
    if fill.avg_price is None:
        raise ValueError(f"{fill.client_order_id} filled nothing: no slippage")
    _require_positive(ref_price, "reference price")
    side = 1.0 if fill.action in _BUY_SIDE else -1.0
    return side * (fill.avg_price / ref_price - 1)


def track(
    *,
    inception_as_of: date,
    inception_equity: float,
    as_of: date,
    equity: float,
    sim: Mapping[date, float],
    paper: Mapping[date, float],
    holdings: Sequence[Holding],
    prices: Mapping[str, float],
    slippages: Mapping[str, float],
) -> G100Tracking:
    """The tracking block of the run at ``as_of`` with pre-trade ``equity``.

    ``sim`` is the simulated NAV per date (1.0 at the inception close); ``paper`` the paper
    NAV points, each compared with ``sim`` x ``inception_equity`` on its own date (points with
    no simulated date are left out). ValueError when ``sim`` has no point on ``as_of``.
    """
    if as_of not in sim:
        raise ValueError(f"the simulated G100 has no point on {as_of}")
    sim_nav = sim[as_of] * inception_equity
    _require_positive(equity, "paper equity")
    _require_positive(sim_nav, "simulated NAV")
    pairs = [
        NavPair(day, nav, sim[day] * inception_equity)
        for day, nav in sorted(paper.items())
        if day in sim
    ]
    values = list(slippages.values())
    return G100Tracking(
        inception_as_of=inception_as_of,
        inception_equity=inception_equity,
        sim_nav=sim_nav,
        paper_nav=equity,
        tracking_diff=equity / sim_nav - 1,
        tracking_error=tracking_error(pairs),
        weight_drift=weight_drift(holdings, prices, equity),
        residual_cash_weight=cash(holdings, prices, equity) / equity,
        slippage=dict(slippages),
        mean_slippage=sum(values) / len(values) if values else None,
    )


def _require_positive(value: float, what: str) -> None:
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{what} must be positive and finite, got {value}")


def _require_prices(prices: Mapping[str, float]) -> None:
    for ticker in G100_TICKERS:
        price = prices.get(ticker)
        if price is None or not (math.isfinite(price) and price > 0):
            raise ValueError(f"no usable price for {ticker}: {price!r}")


def _log_ratio(pair: NavPair) -> float:
    _require_positive(pair.paper, f"paper NAV on {pair.as_of}")
    _require_positive(pair.sim, f"simulated NAV on {pair.as_of}")
    return math.log(pair.paper / pair.sim)


def _month(day: date) -> int:
    return day.year * MONTHS_PER_YEAR + day.month
