"""Breaker flatten: one closing order per held position, at its exact size.

Pure: prices come from the caller. SELL closes a long and BUY_TO_COVER a short, so every
order is a reducing leg and the broker's oversell / over-cover checks pass exactly.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from hedge_fund.domain.orders import Holding, Order, OrderAction


def flatten_orders(holdings: tuple[Holding, ...], prices: Mapping[str, float]) -> list[Order]:
    """SELL every long and BUY_TO_COVER every short for its exact held shares, by ticker.

    A zero position gets no order. Raises ValueError when a held ticker has no finite
    price > 0 in ``prices``.
    """
    orders: list[Order] = []
    for holding in sorted(holdings, key=lambda h: h.ticker):
        if holding.shares == 0:
            continue
        price = prices.get(holding.ticker)
        if price is None or not math.isfinite(price) or price <= 0:
            raise ValueError(
                f"price for {holding.ticker} must be a finite number > 0, got {price!r}"
            )
        action = OrderAction.SELL if holding.shares > 0 else OrderAction.BUY_TO_COVER
        shares = abs(holding.shares)
        orders.append(
            Order(
                ticker=holding.ticker,
                action=action,
                shares=shares,
                ref_price=price,
                notional=shares * price,
            )
        )
    return orders
