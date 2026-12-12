"""The book a plan leaves behind once executed: deferred flip open legs are not sent.

Pure: no I/O. ``services/execution.py`` defers a flip's open leg (the close leg goes first, the
open leg waits for the next cycle), so right after execution the flipped name is flat, not at
its target weight. The risk veto must also hold on that book.
"""

from __future__ import annotations

from dataclasses import replace

from hedge_fund.domain.orders import OrderPlan
from hedge_fund.domain.portfolio import TargetPortfolio
from hedge_fund.engine.execution.prepare import prepare_submission


def resulting_book(target: TargetPortfolio, plan: OrderPlan) -> TargetPortfolio:
    """``target`` with every name whose open leg ``plan`` defers left flat (post-reduce).

    ``target`` itself when nothing is deferred. ``gross``, ``net`` and ``beta`` are recomputed
    from the kept positions; ``expected_vol`` is the target's (it is not re-estimated here).
    Raises ValueError for a plan ``prepare_submission`` rejects.
    """
    prepared = prepare_submission(plan)
    flipped = {
        request.order.ticker
        for request in prepared.opening
        if request.client_order_id in prepared.deferred
    }
    if not flipped:
        return target
    kept = tuple(position for position in target.positions if position.ticker not in flipped)
    return replace(
        target,
        positions=kept,
        gross=sum(abs(position.weight) for position in kept),
        net=sum(position.weight for position in kept),
        beta=sum(position.weight * position.beta for position in kept),
    )
