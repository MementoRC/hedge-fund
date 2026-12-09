"""plan_rebalance: whole shares to 25% each, sells before buys, skips and residuals (spec 3.1)."""

from __future__ import annotations

import math
from datetime import date

import pytest

from hedge_fund.domain.g100 import SKIPPED_MIN_ORDER, TARGETS
from hedge_fund.domain.orders import SKIPPED_ROUNDS_TO_ZERO, Holding, Order, OrderAction
from hedge_fund.engine.allocation.g100_plan import plan_rebalance

AS_OF = date(2025, 3, 31)
BUY, SELL = OrderAction.BUY, OrderAction.SELL


def test_the_first_run_from_cash_buys_each_etf_to_25_percent() -> None:
    prices = {"SPY": 500.0, "TLT": 90.0, "GLD": 200.0, "SHY": 82.0}

    plan = plan_rebalance(TARGETS, (), prices, 100_000.0, as_of=AS_OF)

    assert plan.orders == (
        Order("GLD", BUY, 125, 200.0, 25_000.0),
        Order("SHY", BUY, 304, 82.0, 24_928.0),
        Order("SPY", BUY, 50, 500.0, 25_000.0),
        Order("TLT", BUY, 277, 90.0, 24_930.0),
    )
    assert plan.skipped == {}
    assert plan.residual_weight == pytest.approx(
        {"GLD": 0.0, "SHY": -0.00072, "SPY": 0.0, "TLT": -0.0007}
    )
    assert (plan.as_of, plan.blocked) == (AS_OF, None)


def test_a_drifted_book_is_rebalanced_fully_sells_first() -> None:
    prices = {"SPY": 560.0, "TLT": 85.0, "GLD": 210.0, "SHY": 82.0}
    holdings = (Holding("GLD", 125), Holding("SHY", 304), Holding("SPY", 50), Holding("TLT", 277))
    equity = 102_865.0  # 142 cash + 28_000 + 23_545 + 26_250 + 24_928

    plan = plan_rebalance(TARGETS, holdings, prices, equity, as_of=AS_OF)

    assert plan.orders == (
        Order("GLD", SELL, 3, 210.0, 630.0),
        Order("SPY", SELL, 5, 560.0, 2_800.0),
        Order("SHY", BUY, 9, 82.0, 738.0),
        Order("TLT", BUY, 25, 85.0, 2_125.0),
    )
    assert [order.action for order in plan.orders] == [SELL, SELL, BUY, BUY]
    assert plan.residual_weight == pytest.approx(
        {
            "GLD": 122 * 210.0 / equity - 0.25,
            "SHY": 313 * 82.0 / equity - 0.25,
            "SPY": 45 * 560.0 / equity - 0.25,
            "TLT": 302 * 85.0 / equity - 0.25,
        }
    )


def test_target_shares_are_truncated_toward_zero() -> None:
    prices = {"SPY": 270.0, "TLT": 100.0, "GLD": 100.0, "SHY": 100.0}

    plan = plan_rebalance(TARGETS, (), prices, 100_000.0, as_of=AS_OF)

    spy = next(order for order in plan.orders if order.ticker == "SPY")
    assert spy.shares == math.floor(25_000.0 / 270.0) == 92  # 92.59: rounding would give 93
    assert plan.residual_weight["SPY"] == pytest.approx(-0.0016)


def test_an_order_worth_exactly_the_dollar_minimum_is_kept() -> None:
    prices = dict.fromkeys(TARGETS, 100.0)
    holdings = (Holding("GLD", 250), Holding("SHY", 250), Holding("SPY", 249), Holding("TLT", 250))

    plan = plan_rebalance(TARGETS, holdings, prices, 100_000.0, as_of=AS_OF)

    assert plan.orders == (Order("SPY", BUY, 1, 100.0, 100.0),)
    assert "SPY" not in plan.skipped


def test_a_sell_below_the_dollar_minimum_is_skipped() -> None:
    prices = {"SPY": 60.0, "TLT": 100.0, "GLD": 100.0, "SHY": 100.0}
    holdings = (Holding("GLD", 250), Holding("SHY", 250), Holding("SPY", 417), Holding("TLT", 250))

    plan = plan_rebalance(TARGETS, holdings, prices, 100_000.0, as_of=AS_OF)

    assert plan.orders == ()  # SPY needs to sell 1 share = $60 < MIN_ORDER_USD
    assert plan.skipped["SPY"] == SKIPPED_MIN_ORDER


def test_a_mixed_plan_has_orders_and_skips_together() -> None:
    prices = {"SPY": 100.0, "TLT": 100.0, "GLD": 40.0, "SHY": 100.0}
    holdings = (Holding("GLD", 623), Holding("SHY", 250), Holding("SPY", 240), Holding("TLT", 250))

    plan = plan_rebalance(TARGETS, holdings, prices, 100_000.0, as_of=AS_OF)

    assert plan.orders == (Order("SPY", BUY, 10, 100.0, 1_000.0),)
    assert plan.skipped == {
        "GLD": SKIPPED_MIN_ORDER,
        "SHY": SKIPPED_ROUNDS_TO_ZERO,
        "TLT": SKIPPED_ROUNDS_TO_ZERO,
    }


def test_an_order_below_the_dollar_minimum_is_skipped() -> None:
    prices = {"SPY": 100.0, "TLT": 100.0, "GLD": 40.0, "SHY": 100.0}
    holdings = (Holding("GLD", 623), Holding("SHY", 250), Holding("SPY", 250), Holding("TLT", 250))

    plan = plan_rebalance(TARGETS, holdings, prices, 100_000.0, as_of=AS_OF)  # 80 cash

    assert plan.orders == ()  # GLD needs 2 shares = $80 < MIN_ORDER_USD
    assert plan.skipped == {
        "GLD": SKIPPED_MIN_ORDER,
        "SHY": SKIPPED_ROUNDS_TO_ZERO,
        "SPY": SKIPPED_ROUNDS_TO_ZERO,
        "TLT": SKIPPED_ROUNDS_TO_ZERO,
    }
    assert plan.residual_weight["GLD"] == pytest.approx(-0.0008)


def test_a_book_on_target_is_a_no_op_month() -> None:
    prices = dict.fromkeys(TARGETS, 100.0)
    holdings = tuple(Holding(ticker, 250) for ticker in sorted(TARGETS))

    plan = plan_rebalance(TARGETS, holdings, prices, 100_000.0, as_of=AS_OF)

    assert plan.orders == ()
    assert plan.skipped == dict.fromkeys(sorted(TARGETS), SKIPPED_ROUNDS_TO_ZERO)
    assert plan.residual_weight == dict.fromkeys(sorted(TARGETS), 0.0)


def test_holdings_outside_the_targets_are_left_to_the_guards() -> None:
    prices = dict.fromkeys(TARGETS, 100.0)

    plan = plan_rebalance(TARGETS, (Holding("QQQ", 5),), prices, 100_000.0, as_of=AS_OF)

    assert {order.ticker for order in plan.orders} == set(TARGETS)
    assert "QQQ" not in plan.skipped
    assert "QQQ" not in plan.residual_weight


def test_a_non_positive_equity_raises() -> None:
    with pytest.raises(ValueError, match="equity must be positive"):
        plan_rebalance(TARGETS, (), dict.fromkeys(TARGETS, 100.0), 0.0, as_of=AS_OF)


@pytest.mark.parametrize("bad", [None, math.nan, 0.0, -1.0])
def test_a_missing_or_unusable_price_raises(bad: float | None) -> None:
    prices: dict[str, float] = {"SPY": 100.0, "GLD": 100.0, "SHY": 100.0}
    if bad is not None:
        prices["TLT"] = bad
    with pytest.raises(ValueError, match="no usable price for TLT"):
        plan_rebalance(TARGETS, (), prices, 100_000.0, as_of=AS_OF)
