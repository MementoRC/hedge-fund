"""Breaker flatten: one exact-size closing order per held position."""

from __future__ import annotations

import math
from datetime import date

import pytest

from hedge_fund.domain.orders import Holding, Order, OrderAction, OrderPlan
from hedge_fund.engine.execution import prepare_submission
from hedge_fund.engine.orders.flatten import flatten_orders


def test_longs_are_sold_and_shorts_covered_at_their_exact_size() -> None:
    holdings = (Holding("AAA", 10), Holding("BBB", -4))
    assert flatten_orders(holdings, {"AAA": 50.0, "BBB": 20.0}) == [
        Order("AAA", OrderAction.SELL, 10, 50.0, 500.0),
        Order("BBB", OrderAction.BUY_TO_COVER, 4, 20.0, 80.0),
    ]


def test_orders_come_by_ticker() -> None:
    holdings = (Holding("ZZZ", 1), Holding("AAA", -2))
    assert [order.ticker for order in flatten_orders(holdings, {"AAA": 1.0, "ZZZ": 1.0})] == [
        "AAA",
        "ZZZ",
    ]


def test_zero_positions_and_an_empty_book_give_no_orders() -> None:
    assert flatten_orders((Holding("AAA", 0),), {}) == []
    assert flatten_orders((), {}) == []


@pytest.mark.parametrize("price", [None, 0.0, -1.0, math.nan, math.inf])
def test_a_held_name_without_a_usable_price_raises(price: float | None) -> None:
    prices = {} if price is None else {"AAA": price}
    with pytest.raises(ValueError, match="price for AAA must be a finite number > 0"):
        flatten_orders((Holding("AAA", 5),), prices)


def test_the_closing_plan_prepares_as_reducing_requests_only() -> None:
    orders = flatten_orders((Holding("AAA", 10), Holding("BBB", -4)), {"AAA": 50.0, "BBB": 20.0})
    prepared = prepare_submission(OrderPlan(date(2026, 9, 30), tuple(orders), {}, {}, None))
    assert [request.client_order_id for request in prepared.reducing] == [
        "hf-2026-09-30-AAA-sell-10",
        "hf-2026-09-30-BBB-buy_to_cover-4",
    ]
    assert prepared.opening == ()
