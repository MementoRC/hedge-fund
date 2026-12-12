"""g100_guards.check: the book's deterministic veto, one test per rule (spec 3.1)."""

from __future__ import annotations

import math
from datetime import date

import pytest

from hedge_fund.domain.g100 import TARGETS
from hedge_fund.domain.orders import Holding, Order, OrderAction, OrderPlan
from hedge_fund.engine.allocation.g100_guards import check
from hedge_fund.engine.allocation.g100_plan import plan_rebalance

AS_OF = date(2025, 3, 31)
PRICES = dict.fromkeys(TARGETS, 100.0)
EQUITY = 100_000.0
BUY, SELL = OrderAction.BUY, OrderAction.SELL


def _plan(*orders: Order) -> OrderPlan:
    return OrderPlan(as_of=AS_OF, orders=orders, skipped={}, residual_weight={}, blocked=None)


def _order(ticker: str, action: OrderAction, shares: int) -> Order:
    return Order(ticker, action, shares, 100.0, shares * 100.0)


def _checks(plan: OrderPlan, holdings: tuple[Holding, ...] = ()) -> list[str]:
    return [violation.check for violation in check(plan, holdings, PRICES, EQUITY)]


def test_a_clean_first_run_passes() -> None:
    plan = plan_rebalance(TARGETS, (), PRICES, EQUITY, as_of=AS_OF)

    assert check(plan, (), PRICES, EQUITY) == []


def test_a_short_holding_is_a_long_only_violation() -> None:
    assert "long_only:SPY" in _checks(_plan(), (Holding("SPY", -10),))


def test_a_plan_that_goes_short_is_a_long_only_violation() -> None:
    assert "long_only:SPY" in _checks(_plan(_order("SPY", SELL, 10)))


def test_a_foreign_holding_is_a_ticker_violation() -> None:
    plan = plan_rebalance(TARGETS, (), PRICES, EQUITY, as_of=AS_OF)

    violations = check(plan, (Holding("QQQ", 5),), PRICES, EQUITY)

    assert [violation.check for violation in violations] == ["ticker:QQQ"]
    assert math.isnan(violations[0].observed)
    assert math.isnan(violations[0].limit)


def test_a_foreign_order_is_a_ticker_violation() -> None:
    assert "ticker:QQQ" in _checks(_plan(_order("QQQ", BUY, 10)))


def test_buying_more_than_cash_after_sells_is_leverage() -> None:
    plan = _plan(*(_order(ticker, BUY, 260) for ticker in sorted(TARGETS)))  # 26% each

    violations = check(plan, (), PRICES, EQUITY)

    assert [violation.check for violation in violations] == ["leverage"]
    assert (violations[0].observed, violations[0].limit) == (104_000.0, 100_000.0)


def test_a_post_trade_weight_more_than_2pp_off_target_is_a_violation() -> None:
    plan = _plan(
        _order("GLD", BUY, 240),
        _order("SHY", BUY, 240),
        _order("SPY", BUY, 280),
        _order("TLT", BUY, 240),
    )

    violations = check(plan, (), PRICES, EQUITY)

    assert [violation.check for violation in violations] == ["weight:SPY"]
    assert violations[0].observed == pytest.approx(0.03)
    assert violations[0].limit == 0.02


def test_an_order_above_30_percent_of_equity_is_a_violation() -> None:
    holdings = (Holding("GLD", 200), Holding("SHY", 200), Holding("SPY", 600))  # no cash
    plan = _plan(
        _order("SPY", SELL, 350),  # 35% of equity
        _order("GLD", BUY, 50),
        _order("SHY", BUY, 50),
        _order("TLT", BUY, 250),
    )

    violations = check(plan, holdings, PRICES, EQUITY)

    assert [violation.check for violation in violations] == ["order_size:SPY"]
    assert violations[0].observed == pytest.approx(0.35)


def test_violations_are_sorted_and_nothing_is_repaired() -> None:
    plan = _plan(_order("QQQ", BUY, 1100))  # 110% of equity, above the 101,000 of cash

    checks = _checks(plan, (Holding("SPY", -10),))

    assert checks == [
        "leverage",
        "long_only:SPY",
        "order_size:QQQ",
        "ticker:QQQ",
        "weight:GLD",
        "weight:SHY",
        "weight:SPY",
        "weight:TLT",
    ]
    assert plan.orders == (_order("QQQ", BUY, 1100),)


def test_a_weight_exactly_2pp_off_target_passes() -> None:
    assert "weight:SPY" not in _checks(_plan(_order("SPY", BUY, 270)))  # 27% vs 25%


def test_a_weight_2_1pp_off_target_is_a_violation() -> None:
    assert "weight:SPY" in _checks(_plan(_order("SPY", BUY, 271)))  # 27.1% vs 25%


def test_an_order_of_exactly_30_percent_of_equity_passes() -> None:
    assert "order_size:SPY" not in _checks(_plan(_order("SPY", BUY, 300)))


def test_an_order_of_30_5_percent_of_equity_is_a_violation() -> None:
    assert "order_size:SPY" in _checks(_plan(_order("SPY", BUY, 305)))


def test_buys_exactly_equal_to_cash_pass() -> None:
    plan = _plan(*(_order(ticker, BUY, 250) for ticker in sorted(TARGETS)))  # 100% of equity

    assert check(plan, (), PRICES, EQUITY) == []


def test_sells_can_fund_buys_that_exceed_starting_cash() -> None:
    holdings = (Holding("GLD", 250), Holding("SHY", 250), Holding("SPY", 500))  # no cash
    plan = _plan(_order("SPY", SELL, 250), _order("TLT", BUY, 250))

    assert check(plan, holdings, PRICES, EQUITY) == []


@pytest.mark.parametrize("bad", [None, math.nan, math.inf, 0.0, -100.0])
def test_a_missing_or_unusable_target_price_raises(bad: float | None) -> None:
    prices = dict(PRICES)
    if bad is None:
        del prices["TLT"]
    else:
        prices["TLT"] = bad

    with pytest.raises(ValueError, match="no usable price for TLT"):
        check(_plan(), (), prices, EQUITY)


def test_a_non_positive_equity_raises() -> None:
    with pytest.raises(ValueError, match="equity must be positive"):
        check(_plan(), (), PRICES, 0.0)
