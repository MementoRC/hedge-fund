"""Hand-built G100 reports and legs for the engine, store and service tests."""

from __future__ import annotations

import dataclasses
from datetime import UTC, date, datetime
from typing import Any

from hedge_fund.domain.execution import OrderRequest, SubmitStatus
from hedge_fund.domain.g100 import Approval, G100Leg, G100Report, G100Status
from hedge_fund.domain.orders import Order, OrderAction

AS_OF = date(2025, 3, 31)
STARTED = datetime(2025, 3, 31, 23, 30, tzinfo=UTC)

BASE = G100Report(
    status=G100Status.SUBMITTED,
    as_of=AS_OF,
    started_at=STARTED,
    finished_at=STARTED,
    dry_run=False,
    late=False,
    tracking_excluded=False,
    delay_weekdays=0,
    pre_trade_equity=100_000.0,
    equity_observed_at=STARTED,
    holdings=(),
    reference_prices={},
    planned_orders=None,
    orders=(),
    planned_client_order_ids=(),
    execution_interrupted=False,
    violations=(),
    approval=Approval.APPROVED,
    tracking=None,
    failed_stage=None,
    error=None,
)


def leg(
    ticker: str,
    status: SubmitStatus | None,
    *,
    as_of: date = AS_OF,
    action: OrderAction = OrderAction.BUY,
    shares: int = 10,
    ref_price: float = 100.0,
) -> G100Leg:
    """A leg with the id ``prepare_submission`` would give it."""
    order = Order(
        ticker=ticker,
        action=action,
        shares=shares,
        ref_price=ref_price,
        notional=shares * ref_price,
    )
    request = OrderRequest(
        order=order, client_order_id=f"hf-{as_of.isoformat()}-{ticker}-{action.value}-{shares}"
    )
    broker_order_id = None if status is None else f"b-{ticker}"
    return G100Leg(request=request, status=status, broker_order_id=broker_order_id, reason=None)


def report(**changes: Any) -> G100Report:
    """BASE with ``changes`` applied."""
    return dataclasses.replace(BASE, **changes)
