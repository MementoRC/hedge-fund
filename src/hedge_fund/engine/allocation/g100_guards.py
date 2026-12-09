"""The G100 book's deterministic risk veto: it checks a plan and never repairs it. Pure.

This is the book's risk engine: it runs before the approval prompt and any violation vetoes
the plan. The stock cycle's breakers (``check_risk`` / ``assess`` / ``RiskVerdict``) do not
apply to this static book.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from hedge_fund.domain.g100 import MAX_ORDER_WEIGHT, TARGETS, WEIGHT_TOLERANCE
from hedge_fund.domain.orders import Holding, OrderAction, OrderPlan
from hedge_fund.domain.risk import Violation

_EPSILON = 1e-9
_BUYING = frozenset({OrderAction.BUY, OrderAction.BUY_TO_COVER})


def check(
    plan: OrderPlan,
    holdings: Sequence[Holding],
    prices: Mapping[str, float],
    equity: float,
) -> list[Violation]:
    """Every violated rule, sorted by (check, detail); empty when the plan may be shown.

    Rules: long-only (no short holding, no short post-trade position); only the G100 tickers,
    held or ordered; buy cost within cash after sells, cash being ``equity`` minus the
    holdings at ``prices`` (a planned-cash guard: the paper account would allow margin);
    each target's post-trade value / ``equity`` within WEIGHT_TOLERANCE of its target, at
    ``prices`` (the as_of closes, residual cash excluded); no order above MAX_ORDER_WEIGHT of
    ``equity``. ValueError for a non-positive equity, or for a missing, non-finite or
    non-positive price for any target ticker.
    """
    if not equity > 0:
        raise ValueError(f"equity must be positive, got {equity}")
    for ticker in sorted(TARGETS):
        price = prices.get(ticker)
        if price is None or not math.isfinite(price) or price <= 0:
            raise ValueError(f"no usable price for {ticker}: {price!r}")
    held = {holding.ticker: holding.shares for holding in holdings}
    post = _post_trade(plan, held)
    found = [
        *_long_only(held, post),
        *_foreign(held, plan),
        *_leverage(plan, held, prices, equity),
        *_weights(post, prices, equity),
        *_order_sizes(plan, equity),
    ]
    return sorted(found, key=lambda violation: (violation.check, violation.detail))


def _post_trade(plan: OrderPlan, held: Mapping[str, int]) -> dict[str, int]:
    post = dict(held)
    for order in plan.orders:
        sign = 1 if order.action in _BUYING else -1
        post[order.ticker] = post.get(order.ticker, 0) + sign * order.shares
    return post


def _long_only(held: Mapping[str, int], post: Mapping[str, int]) -> list[Violation]:
    short = sorted(
        {ticker for ticker, shares in held.items() if shares < 0}
        | {ticker for ticker, shares in post.items() if shares < 0}
    )
    return [
        Violation(
            f"long_only:{ticker}",
            float(min(held.get(ticker, 0), post[ticker])),
            0.0,
            f"{ticker} is short: held {held.get(ticker, 0)}, post-trade {post[ticker]}",
        )
        for ticker in short
    ]


def _foreign(held: Mapping[str, int], plan: OrderPlan) -> list[Violation]:
    tickers = sorted((set(held) | {order.ticker for order in plan.orders}) - set(TARGETS))
    return [
        Violation(f"ticker:{ticker}", math.nan, math.nan, f"{ticker} is not a G100 ticker")
        for ticker in tickers
    ]


def _leverage(
    plan: OrderPlan, held: Mapping[str, int], prices: Mapping[str, float], equity: float
) -> list[Violation]:
    cash = equity - sum(shares * prices[t] for t, shares in held.items() if t in prices)
    sells = sum(order.notional for order in plan.orders if order.action not in _BUYING)
    buys = sum(order.notional for order in plan.orders if order.action in _BUYING)
    available = cash + sells
    if buys <= available + _EPSILON:
        return []
    return [
        Violation(
            "leverage",
            float(buys),
            float(available),
            f"buys {buys:,.2f} exceed cash after sells {available:,.2f}",
        )
    ]


def _weights(
    post: Mapping[str, int], prices: Mapping[str, float], equity: float
) -> list[Violation]:
    found: list[Violation] = []
    for ticker, target in sorted(TARGETS.items()):
        weight = post.get(ticker, 0) * prices[ticker] / equity
        off = abs(weight - target)
        if off > WEIGHT_TOLERANCE + _EPSILON:
            found.append(
                Violation(
                    f"weight:{ticker}",
                    off,
                    WEIGHT_TOLERANCE,
                    f"{ticker} post-trade weight {weight:.4f} vs target {target:.2f}",
                )
            )
    return found


def _order_sizes(plan: OrderPlan, equity: float) -> list[Violation]:
    return [
        Violation(
            f"order_size:{order.ticker}",
            order.notional / equity,
            MAX_ORDER_WEIGHT,
            f"{order.action.value} {order.shares} {order.ticker} is "
            f"{order.notional / equity:.2%} of equity",
        )
        for order in plan.orders
        if order.notional / equity > MAX_ORDER_WEIGHT + _EPSILON
    ]
