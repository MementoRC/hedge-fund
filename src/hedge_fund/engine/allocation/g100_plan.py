"""G100 rebalance planner: whole shares to the target weights, sells before buys. Pure.

There is no pre-trade band: every run rebalances fully to target, and the plan is empty only
when whole-share truncation and the MIN_ORDER_USD skips leave no order. The result is an
``OrderPlan``, so ``prepare_submission`` and ``execute_plan`` take it unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date

from hedge_fund.domain.g100 import MIN_ORDER_USD, SKIPPED_MIN_ORDER
from hedge_fund.domain.orders import (
    SKIPPED_ROUNDS_TO_ZERO,
    Holding,
    Order,
    OrderAction,
    OrderPlan,
)


def plan_rebalance(
    targets: Mapping[str, float],
    holdings: Sequence[Holding],
    prices: Mapping[str, float],
    equity: float,
    *,
    as_of: date,
) -> OrderPlan:
    """Orders taking each target ticker to ``floor(weight x equity / price)`` whole shares.

    Sells come first, then buys, each in ticker order. A ticker whose change is zero shares is
    skipped as SKIPPED_ROUNDS_TO_ZERO, one whose order is worth less than MIN_ORDER_USD as
    SKIPPED_MIN_ORDER. ``residual_weight`` is the post-trade weight minus the target, per
    target ticker at ``prices`` and the pre-trade ``equity``. Holdings outside ``targets`` are
    left alone (the guards veto them). ValueError for a non-positive equity or a missing,
    non-finite or non-positive price.
    """
    if not equity > 0:
        raise ValueError(f"equity must be positive, got {equity}")
    held = {holding.ticker: holding.shares for holding in holdings}
    sells: list[Order] = []
    buys: list[Order] = []
    skipped: dict[str, str] = {}
    post: dict[str, int] = {}
    for ticker in sorted(targets):
        price = _price(prices, ticker)
        current = held.get(ticker, 0)
        delta = math.floor(targets[ticker] * equity / price) - current
        reason = _skip(delta, price)
        if reason is not None:
            skipped[ticker] = reason
            post[ticker] = current
            continue
        post[ticker] = current + delta
        action = OrderAction.BUY if delta > 0 else OrderAction.SELL
        order = Order(ticker, action, abs(delta), price, abs(delta) * price)
        (buys if delta > 0 else sells).append(order)
    residual = {
        ticker: post[ticker] * prices[ticker] / equity - targets[ticker]
        for ticker in sorted(targets)
    }
    return OrderPlan(
        as_of=as_of,
        orders=(*sells, *buys),
        skipped=skipped,
        residual_weight=residual,
        blocked=None,
    )


def _skip(delta: int, price: float) -> str | None:
    if delta == 0:
        return SKIPPED_ROUNDS_TO_ZERO
    if abs(delta) * price < MIN_ORDER_USD:
        return SKIPPED_MIN_ORDER
    return None


def _price(prices: Mapping[str, float], ticker: str) -> float:
    price = prices.get(ticker)
    if price is None or not math.isfinite(price) or price <= 0:
        raise ValueError(f"no usable price for {ticker}: {price!r}")
    return price
