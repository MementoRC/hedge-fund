"""Which G100 client_order_ids settle must look up, and which runs used up their month. Pure.

``submitted_orders`` reads CycleReports only, so this mirrors its rules for G100 reports:
ACCEPTED and DUPLICATE legs are acknowledged; ERROR legs and the planned ids of an interrupted
submission are unacknowledged (outcome unknown), with requests from the legs or, for an id with
no leg, from ``prepare_submission`` of the plan (an id with neither cannot be built and is
left out); REJECTED, DEFERRED, SKIPPED and not-sent legs of other runs need no fill. The earliest report keeps the request and ``started_at``; any acknowledgement wins.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Sequence
from datetime import date

from hedge_fund.domain.execution import OrderRequest, SubmitStatus
from hedge_fund.domain.g100 import G100Report, G100Status
from hedge_fund.domain.ledger import SubmittedOrder
from hedge_fund.engine.execution.prepare import prepare_submission

_ACKNOWLEDGED = frozenset({SubmitStatus.ACCEPTED, SubmitStatus.DUPLICATE})
_SENT = frozenset(
    {SubmitStatus.ACCEPTED, SubmitStatus.DUPLICATE, SubmitStatus.REJECTED, SubmitStatus.ERROR}
)
_MONTH_USED = frozenset({G100Status.SUBMITTED, G100Status.NO_TRADES})
_FAILED = frozenset({G100Status.ERROR, G100Status.INTERRUPTED})


def g100_submitted_orders(reports: Iterable[G100Report]) -> dict[str, SubmittedOrder]:
    """client_order_id -> SubmittedOrder for every leg of a non-dry-run report that needs a fill."""
    orders: dict[str, SubmittedOrder] = {}
    live = sorted((item for item in reports if not item.dry_run), key=lambda item: item.started_at)
    for report in live:
        as_of = report.as_of
        if as_of is None:
            continue
        for request, acknowledged in _needs_fill(report):
            cid = request.client_order_id
            existing = orders.get(cid)
            if existing is None:
                orders[cid] = SubmittedOrder(
                    request=request,
                    cycle_as_of=as_of,
                    started_at=report.started_at,
                    acknowledged=acknowledged,
                )
            elif acknowledged and not existing.acknowledged:
                orders[cid] = dataclasses.replace(existing, acknowledged=True)
    return orders


def counts_as_submitted(report: G100Report) -> bool:
    """True when a non-dry-run report used up its as_of: SUBMITTED (all legs rejected too),
    NO_TRADES, or ERROR / INTERRUPTED with a sent leg (any broker answer, or the planned ids
    of an interrupted submission). Does not look at ``as_of``: the caller filters unresolved reports."""
    if report.dry_run:
        return False
    if report.status in _MONTH_USED:
        return True
    sent = report.execution_interrupted or any(leg.status in _SENT for leg in report.orders)
    return report.status in _FAILED and sent


def previous_cycle_orders(reports: Sequence[G100Report], as_of: date) -> dict[str, SubmittedOrder]:
    """The orders of the latest cycle before ``as_of`` that counts as submitted; empty if none."""
    earlier = [
        report.as_of
        for report in reports
        if report.as_of is not None and report.as_of < as_of and counts_as_submitted(report)
    ]
    previous = max(earlier, default=None)
    return {
        cid: order
        for cid, order in g100_submitted_orders(reports).items()
        if order.cycle_as_of == previous
    }


def _needs_fill(report: G100Report) -> list[tuple[OrderRequest, bool]]:
    found: list[tuple[OrderRequest, bool]] = []
    for leg in report.orders:
        if leg.status in _ACKNOWLEDGED:
            found.append((leg.request, True))
        elif leg.status is SubmitStatus.ERROR:
            found.append((leg.request, False))
    if report.execution_interrupted:
        known = {request.client_order_id for request, _ in found}
        requests = _planned_requests(report)
        found.extend(
            (requests[cid], False)
            for cid in report.planned_client_order_ids
            if cid not in known and cid in requests
        )
    return found


def _planned_requests(report: G100Report) -> dict[str, OrderRequest]:
    """Requests by id from the legs and the prepared plan; a planned id in neither has no request."""
    requests = {leg.request.client_order_id: leg.request for leg in report.orders}
    if report.planned_orders is not None:
        try:
            prepared = prepare_submission(report.planned_orders)
        except ValueError:
            return requests
        for request in (*prepared.reducing, *prepared.opening):
            requests.setdefault(request.client_order_id, request)
    return requests
