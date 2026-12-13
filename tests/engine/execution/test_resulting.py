"""The book a plan leaves after execution: deferred flip open legs stay at their reduced state."""

from __future__ import annotations

import pytest

from hedge_fund.domain.orders import Order, OrderAction, OrderPlan
from hedge_fund.domain.portfolio import Position, TargetPortfolio
from hedge_fund.domain.shortlist import Side
from hedge_fund.engine.execution.resulting import post_deferral_violations, resulting_book
from hedge_fund.engine.risk.limits import RiskLimits
from tests.cycle_world import AS_OF

PRICE = 100.0


def _order(ticker: str, action: OrderAction, shares: int) -> Order:
    return Order(
        ticker=ticker, action=action, shares=shares, ref_price=PRICE, notional=shares * PRICE
    )


def _plan(*orders: Order) -> OrderPlan:
    return OrderPlan(as_of=AS_OF, orders=orders, skipped={}, residual_weight={}, blocked=None)


def _position(ticker: str, weight: float, beta: float = 0.5) -> Position:
    return Position(
        ticker=ticker,
        sector="Tech",
        side=Side.LONG if weight > 0 else Side.SHORT,
        weight=weight,
        alpha=0.0,
        beta=beta,
    )


TARGET = TargetPortfolio(
    as_of=AS_OF,
    positions=(_position("A", 0.06), _position("B", -0.06, beta=1.0), _position("C", 0.04)),
    excluded={},
    gross=0.16,
    net=0.04,
    beta=0.0,
    expected_vol=0.07,
)


def test_a_plan_without_a_flip_leaves_the_target_itself() -> None:
    plan = _plan(_order("A", OrderAction.BUY, 10), _order("B", OrderAction.SELL_SHORT, 10))
    assert resulting_book(TARGET, plan) is TARGET


def test_an_empty_plan_leaves_the_target_itself() -> None:
    assert resulting_book(TARGET, _plan()) is TARGET


def test_a_flip_open_leg_is_deferred_so_its_name_is_flat_in_the_resulting_book() -> None:
    plan = _plan(
        _order("B", OrderAction.SELL, 5),  # held long, target short: close, then the open leg
        _order("B", OrderAction.SELL_SHORT, 10),
        _order("A", OrderAction.BUY, 10),
    )
    book = resulting_book(TARGET, plan)
    assert [p.ticker for p in book.positions] == ["A", "C"]
    assert (book.gross, book.net) == pytest.approx((0.10, 0.10))
    assert book.beta == pytest.approx(0.06 * 0.5 + 0.04 * 0.5)
    assert (book.as_of, book.excluded, book.expected_vol) == (AS_OF, {}, 0.07)


def test_only_the_exposure_caps_are_checked_on_the_resulting_book() -> None:
    # B (short -0.06) is flat after the deferral: Tech nets +0.10, gross 0.10, net 0.10, and
    # A at 0.06 / C at 0.04 break the per-name cap of 0.05 and the beta band, which are not
    # exposure caps of the post-deferral veto
    tight = RiskLimits(sector_net=0.05, net=0.05, gross=0.05, max_weight=0.01, beta_band=0.001)
    plan = _plan(_order("B", OrderAction.SELL, 5), _order("B", OrderAction.SELL_SHORT, 10))
    checks = {v.check for v in post_deferral_violations(TARGET, plan, tight)}
    assert checks == {"sector_net:Tech", "net", "gross"}


def test_no_deferral_no_post_deferral_violations() -> None:
    tight = RiskLimits(sector_net=0.001, net=0.001, gross=0.001)
    assert post_deferral_violations(TARGET, _plan(), tight) == []


def test_a_cover_then_buy_flip_is_deferred_too() -> None:
    plan = _plan(_order("A", OrderAction.BUY_TO_COVER, 5), _order("A", OrderAction.BUY, 10))
    assert [p.ticker for p in resulting_book(TARGET, plan).positions] == ["B", "C"]
