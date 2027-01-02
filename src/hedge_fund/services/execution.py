"""Layer 6a execution: submit an approved order plan, reducing legs first.

Approval (6c), fetching holdings, NAV and prices, cancelling pending orders and fill
reconciliation (6d) are out of scope.
"""

from __future__ import annotations

from collections.abc import Callable

from hedge_fund.domain.execution import (
    REASON_FLIP_DEFERRED,
    REASON_REDUCING_FAILED,
    ExecutionReport,
    OrderRequest,
    SubmitResult,
    SubmitStatus,
)
from hedge_fund.domain.orders import OrderPlan
from hedge_fund.engine.execution import prepare_submission
from hedge_fund.ports.broker import Broker, BrokerError

_HALTING = frozenset({SubmitStatus.REJECTED, SubmitStatus.ERROR, SubmitStatus.SKIPPED})


def execute_plan(
    plan: OrderPlan, broker: Broker, *, refuse_send: Callable[[], str | None] | None = None
) -> ExecutionReport:
    """Submit every reducing leg, then the opening legs unless a reducing leg failed.

    The plan is prepared first, so a malformed plan raises ValueError before any broker
    call. A blocked plan returns an empty report with no broker calls: the risk veto stands.
    A BrokerError from ``submit`` becomes an ERROR result and the run carries on; any other
    exception propagates. A REJECTED or ERROR reducing leg sets ``opening_halted`` and every
    opening leg becomes SKIPPED; otherwise flip open legs are DEFERRED and the other opening
    legs are submitted. Results are one per plan order, in plan order.

    ``refuse_send`` is asked before each send: a reason string means the order is not sent and
    its result is SKIPPED with that reason (a skipped reducing leg halts the opening legs too).
    """
    prepared = prepare_submission(plan)
    if plan.blocked is not None:
        return ExecutionReport(
            as_of=plan.as_of, blocked=plan.blocked, results=(), opening_halted=False
        )
    reducing = [_submit(broker, request, refuse_send) for request in prepared.reducing]
    halted = any(result.status in _HALTING for result in reducing)
    opening = [
        _open(broker, request, prepared.deferred, halted=halted, refuse_send=refuse_send)
        for request in prepared.opening
    ]
    return ExecutionReport(
        as_of=plan.as_of,
        blocked=None,
        results=tuple(reducing + opening),
        opening_halted=halted,
    )


def _open(
    broker: Broker,
    request: OrderRequest,
    deferred: frozenset[str],
    *,
    halted: bool,
    refuse_send: Callable[[], str | None] | None,
) -> SubmitResult:
    """Halt outranks deferral: after a failed reducing leg a flip open leg is SKIPPED."""
    if halted:
        return _unsent(request, SubmitStatus.SKIPPED, REASON_REDUCING_FAILED)
    if request.client_order_id in deferred:
        return _unsent(request, SubmitStatus.DEFERRED, REASON_FLIP_DEFERRED)
    return _submit(broker, request, refuse_send)


def _submit(
    broker: Broker, request: OrderRequest, refuse_send: Callable[[], str | None] | None
) -> SubmitResult:
    """One broker call, unless ``refuse_send`` gives a reason; a BrokerError becomes ERROR so
    the run carries on."""
    reason = refuse_send() if refuse_send is not None else None
    if reason is not None:
        return _unsent(request, SubmitStatus.SKIPPED, reason)
    try:
        return broker.submit(request)
    except BrokerError as exc:
        return _unsent(request, SubmitStatus.ERROR, str(exc))


def _unsent(request: OrderRequest, status: SubmitStatus, reason: str) -> SubmitResult:
    return SubmitResult(request=request, status=status, broker_order_id=None, reason=reason)
