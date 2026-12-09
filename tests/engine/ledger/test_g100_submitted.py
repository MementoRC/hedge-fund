"""The G100 settle reader (mirrors submitted_orders) and which runs use up their month (spec 4.2, 5)."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from hedge_fund.domain.execution import SubmitStatus
from hedge_fund.domain.g100 import G100Report, G100Status
from hedge_fund.domain.orders import OrderPlan
from hedge_fund.engine.ledger.g100_submitted import counts_as_submitted, g100_submitted_orders
from tests.g100_factories import STARTED, leg, report


def _ids(*legs) -> list[str]:
    return [item.request.client_order_id for item in legs]


def test_acknowledged_and_unknown_legs_need_a_fill_and_the_rest_do_not() -> None:
    legs = (
        leg("SPY", SubmitStatus.ACCEPTED),
        leg("TLT", SubmitStatus.DUPLICATE),
        leg("GLD", SubmitStatus.ERROR),
        leg("SHY", SubmitStatus.REJECTED),
        leg("QQQ", SubmitStatus.DEFERRED),
        leg("IWM", SubmitStatus.SKIPPED),
        leg("EFA", None),
    )

    orders = g100_submitted_orders([report(orders=legs)])

    assert {cid: order.acknowledged for cid, order in orders.items()} == {
        legs[0].request.client_order_id: True,
        legs[1].request.client_order_id: True,
        legs[2].request.client_order_id: False,
    }
    first = orders[legs[0].request.client_order_id]
    assert (first.request, first.cycle_as_of, first.started_at) == (
        legs[0].request,
        date(2025, 3, 31),
        STARTED,
    )


def test_every_planned_id_of_an_interrupted_submission_is_unacknowledged() -> None:
    legs = (leg("SPY", None), leg("TLT", None))
    interrupted = report(
        status=G100Status.INTERRUPTED,
        orders=legs,
        planned_client_order_ids=tuple(_ids(*legs)),
        execution_interrupted=True,
    )

    orders = g100_submitted_orders([interrupted])

    assert sorted(orders) == sorted(_ids(*legs))
    assert not any(order.acknowledged for order in orders.values())


def _plan(*legs) -> OrderPlan:
    return OrderPlan(
        as_of=date(2025, 3, 31),
        orders=tuple(item.request.order for item in legs),
        skipped={},
        residual_weight={},
        blocked=None,
    )


def test_a_planned_id_with_no_leg_needs_a_fill_built_from_the_plan() -> None:
    planned = leg("SPY", None)
    interrupted = report(
        status=G100Status.INTERRUPTED,
        orders=(),
        planned_orders=_plan(planned),
        planned_client_order_ids=(planned.request.client_order_id,),
        execution_interrupted=True,
    )

    [order] = g100_submitted_orders([interrupted]).values()

    assert (order.request, order.acknowledged, order.cycle_as_of) == (
        planned.request,
        False,
        date(2025, 3, 31),
    )


def test_a_planned_id_whose_leg_was_rejected_still_needs_a_fill_when_interrupted() -> None:
    rejected = leg("SPY", SubmitStatus.REJECTED)
    interrupted = report(
        status=G100Status.INTERRUPTED,
        orders=(rejected,),
        planned_client_order_ids=(rejected.request.client_order_id,),
        execution_interrupted=True,
    )

    [order] = g100_submitted_orders([interrupted]).values()

    assert (order.request, order.acknowledged) == (rejected.request, False)


def test_a_planned_id_that_was_acknowledged_stays_acknowledged_when_interrupted() -> None:
    accepted = leg("SPY", SubmitStatus.ACCEPTED)
    interrupted = report(
        status=G100Status.INTERRUPTED,
        orders=(accepted,),
        planned_client_order_ids=(accepted.request.client_order_id,),
        execution_interrupted=True,
    )

    [order] = g100_submitted_orders([interrupted]).values()

    assert order.acknowledged is True


def test_a_planned_id_with_no_leg_and_no_usable_plan_cannot_be_built_and_is_skipped() -> None:
    blocked_with_orders = OrderPlan(
        as_of=date(2025, 3, 31),
        orders=(leg("SPY", None).request.order,),
        skipped={},
        residual_weight={},
        blocked="BLOCKED_VETO",
    )
    interrupted = report(
        status=G100Status.INTERRUPTED,
        planned_orders=blocked_with_orders,
        planned_client_order_ids=("hf-2025-03-31-SPY-buy-10",),
        execution_interrupted=True,
    )

    assert g100_submitted_orders([interrupted]) == {}
    assert (
        g100_submitted_orders([report(execution_interrupted=True, planned_client_order_ids=("x",))])
        == {}
    )


def test_unsent_legs_outside_the_planned_ids_of_an_interrupted_run_need_no_fill() -> None:
    legs = (leg("SPY", None), leg("TLT", None))
    interrupted = report(
        status=G100Status.INTERRUPTED,
        orders=legs,
        planned_client_order_ids=(legs[0].request.client_order_id,),
        execution_interrupted=True,
    )

    assert sorted(g100_submitted_orders([interrupted])) == [legs[0].request.client_order_id]


def test_not_sent_legs_of_a_run_that_was_not_interrupted_need_no_fill() -> None:
    legs = (leg("SPY", None),)
    run = report(orders=legs, planned_client_order_ids=tuple(_ids(*legs)))

    assert g100_submitted_orders([run]) == {}


def test_no_reports_means_no_orders() -> None:
    assert g100_submitted_orders([]) == {}


def test_dry_runs_and_unresolved_reports_are_ignored() -> None:
    acked = (leg("SPY", SubmitStatus.ACCEPTED),)

    assert (
        g100_submitted_orders(
            [
                report(dry_run=True, orders=acked),
                report(as_of=None, status=G100Status.ERROR, orders=acked),
            ]
        )
        == {}
    )


def test_the_earliest_report_keeps_the_request_and_any_acknowledgement_wins() -> None:
    first = report(started_at=STARTED, orders=(leg("SPY", SubmitStatus.ERROR),))
    later = report(
        started_at=STARTED + timedelta(hours=1), orders=(leg("SPY", SubmitStatus.ACCEPTED),)
    )

    [order] = g100_submitted_orders([later, first]).values()

    assert (order.started_at, order.acknowledged) == (STARTED, True)


def test_a_later_unacknowledged_report_does_not_demote_an_acknowledged_leg() -> None:
    first = report(started_at=STARTED, orders=(leg("SPY", SubmitStatus.ACCEPTED),))
    later = report(
        started_at=STARTED + timedelta(hours=1), orders=(leg("SPY", SubmitStatus.ERROR),)
    )

    [order] = g100_submitted_orders([first, later]).values()

    assert (order.started_at, order.acknowledged) == (STARTED, True)


@pytest.mark.parametrize(
    ("run", "used"),
    [
        pytest.param(report(status=G100Status.SUBMITTED), True, id="submitted"),
        pytest.param(
            report(status=G100Status.SUBMITTED, orders=(leg("SPY", SubmitStatus.REJECTED),)),
            True,
            id="submitted-all-rejected",
        ),
        pytest.param(report(status=G100Status.NO_TRADES), True, id="no-trades"),
        pytest.param(report(status=G100Status.DECLINED), False, id="declined"),
        pytest.param(report(status=G100Status.VETOED), False, id="vetoed"),
        pytest.param(report(status=G100Status.DRY_RUN, dry_run=True), False, id="dry-run"),
        pytest.param(report(status=G100Status.SUBMITTED, dry_run=True), False, id="dry-flag"),
        pytest.param(report(status=G100Status.WINDOW_CLOSED), False, id="window-closed"),
        pytest.param(report(status=G100Status.NO_TTY), False, id="no-tty"),
        pytest.param(report(status=G100Status.PRICE_TOO_HIGH_FOR_FLOOR), False, id="price"),
        pytest.param(report(status=G100Status.ERROR), False, id="error-nothing-sent"),
        pytest.param(
            report(status=G100Status.ERROR, orders=(leg("SPY", SubmitStatus.ERROR),)),
            True,
            id="error-with-a-sent-leg",
        ),
        pytest.param(
            report(status=G100Status.ERROR, orders=(leg("SPY", SubmitStatus.DEFERRED),)),
            False,
            id="error-with-only-an-unsent-leg",
        ),
        pytest.param(
            report(
                status=G100Status.INTERRUPTED,
                orders=(leg("SPY", None),),
                planned_client_order_ids=("hf-2025-03-31-SPY-buy-10",),
                execution_interrupted=True,
            ),
            True,
            id="interrupted-submission",
        ),
        pytest.param(report(status=G100Status.INTERRUPTED), False, id="interrupted-nothing-sent"),
        pytest.param(
            report(status=G100Status.ERROR, orders=(leg("SPY", SubmitStatus.ACCEPTED),)),
            True,
            id="error-with-an-accepted-leg",
        ),
        pytest.param(
            report(status=G100Status.ERROR, orders=(leg("SPY", SubmitStatus.DUPLICATE),)),
            True,
            id="error-with-a-duplicate-leg",
        ),
        pytest.param(
            report(status=G100Status.ERROR, orders=(leg("SPY", SubmitStatus.REJECTED),)),
            True,
            id="error-with-a-rejected-leg",
        ),
        pytest.param(
            report(
                status=G100Status.INTERRUPTED,
                orders=(leg("SPY", SubmitStatus.ACCEPTED),),
                execution_interrupted=False,
            ),
            True,
            id="interrupted-with-an-accepted-leg-not-flagged",
        ),
        pytest.param(
            report(status=G100Status.ERROR, execution_interrupted=True),
            True,
            id="error-flagged-interrupted-no-legs",
        ),
        pytest.param(
            report(status=G100Status.DRY_RUN, dry_run=False), False, id="dry-run-status-not-flagged"
        ),
        pytest.param(
            report(status=G100Status.ERROR, as_of=None, orders=(leg("SPY", SubmitStatus.ERROR),)),
            True,
            id="unresolved-as-of-is-the-callers-filter",
        ),
    ],
)
def test_which_runs_use_up_their_month(run: G100Report, used: bool) -> None:
    assert counts_as_submitted(run) is used
