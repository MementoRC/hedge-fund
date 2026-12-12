"""Step 6: settle earlier orders, then refuse while one is pending (spec 3.2, 4.1, 4.2, 5)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest

from hedge_fund.adapters.broker.alpaca import ACCOUNT_PATH
from hedge_fund.adapters.ledger import JsonFillStore
from hedge_fund.domain.g100 import G100Status
from hedge_fund.domain.ledger import FillStatus
from hedge_fund.services.g100_cycle import INSPECT, PAST_DEADLINE, G100RefusedError
from tests.cycle_world import Clock
from tests.g100_world import (
    APRIL_EVENING,
    APRIL_FILL,
    APRIL_MIDDAY,
    MARCH_31,
    MARCH_EVENING,
    MAY_EVENING,
    G100World,
    HardKill,
)

FEB_DRY = {"dry_run": True, "any_time": True, "as_of": date(2025, 2, 28)}


@pytest.fixture
def world(tmp_path: Path) -> G100World:
    return G100World(root=tmp_path, now=Clock(MARCH_EVENING))


def _fills(world: G100World):
    return {fill.client_order_id: fill for fill in JsonFillStore(world.root).load_all()}


def _ids(report) -> list[str]:
    return [leg.request.client_order_id for leg in report.orders]


def test_acknowledged_legs_are_settled_and_a_settled_report_is_never_looked_up_again(
    world: G100World,
) -> None:
    march = world.run()
    world.fill_all(march, 101.0)
    world.answer(True)

    april = world.run(APRIL_EVENING)

    assert april.status is G100Status.SUBMITTED
    assert world.alpaca.looked_up == sorted(_ids(march))
    fills = _fills(world)
    assert {
        cid: (fills[cid].status, fills[cid].avg_price, fills[cid].cycle_as_of)
        for cid in _ids(march)
    } == dict.fromkeys(_ids(march), (FillStatus.FILLED, 101.0, MARCH_31))
    world.fill_all(april)
    world.alpaca.looked_up.clear()
    world.answer(True)

    world.run(MAY_EVENING)

    assert world.alpaca.looked_up == sorted(_ids(april))


def test_canceled_and_expired_orders_are_zero_fills(world: G100World) -> None:
    march = world.run()
    first, second, *rest = _ids(march)
    world.alpaca.finish(first, "canceled")
    world.alpaca.finish(second, "expired")
    for cid in rest:
        world.alpaca.fill(cid, 100.0, APRIL_FILL)
    world.answer(False)

    world.run(APRIL_EVENING)

    fills = _fills(world)
    assert (fills[first].status, fills[first].filled_shares, fills[first].avg_price) == (
        FillStatus.CANCELED,
        0,
        None,
    )
    assert (fills[second].status, fills[second].filled_at) == (FillStatus.EXPIRED, None)
    assert {fills[cid].status for cid in rest} == {FillStatus.FILLED}


def test_a_partially_filled_then_canceled_order_records_the_shares_it_filled(
    world: G100World,
) -> None:
    march = world.run()
    partial, *rest = _ids(march)
    world.alpaca.fill(partial, 100.0, APRIL_FILL)
    world.alpaca.orders[partial].update(status="canceled", filled_qty="1")
    for cid in rest:
        world.alpaca.fill(cid, 100.0, APRIL_FILL)
    world.answer(False)

    world.run(APRIL_EVENING)

    fill = _fills(world)[partial]
    requested = march.orders[0].request.order.shares
    assert requested > 1
    assert (fill.status, fill.filled_shares, fill.requested_shares) == (
        FillStatus.PARTIAL_TERMINAL,
        1,
        requested,
    )
    assert (fill.avg_price, fill.filled_at) == (100.0, APRIL_FILL)


def test_problem_orders_and_pending_orders_together_report_the_problems(
    world: G100World,
) -> None:
    march = world.run()
    bad, gone, *_pending = _ids(march)
    world.alpaca.lookup_bodies[bad] = {"client_order_id": bad, "asset_class": "crypto"}
    del world.alpaca.orders[gone]  # acknowledged, so not found is a problem too

    with pytest.raises(G100RefusedError) as refused:
        world.run(APRIL_EVENING)  # the other two stay accepted, so they are pending

    message = str(refused.value)
    assert "2 earlier G100 order(s) cannot be settled" in message
    assert INSPECT in message
    assert bad in message
    assert gone in message
    assert "still pending" not in message
    assert PAST_DEADLINE not in message


def test_a_pending_order_before_its_deadline_blocks_the_run(world: G100World) -> None:
    march = world.run()

    with pytest.raises(G100RefusedError) as refused:
        world.run(APRIL_MIDDAY, **FEB_DRY)  # Apr 1 10:00 ET, the deadline is 16:00 ET

    message = str(refused.value)
    assert all(cid in message for cid in _ids(march))
    assert "pending until its opening-auction fill" in message
    assert PAST_DEADLINE not in message
    assert "cancel" not in message.lower()


def test_a_pending_order_past_its_nominal_deadline_blocks_with_the_holiday_wording(
    world: G100World,
) -> None:
    march = world.run()
    world.alpaca.calls.clear()
    world.answer(True)

    with pytest.raises(G100RefusedError) as refused:
        world.run(APRIL_EVENING)

    message = str(refused.value)
    assert PAST_DEADLINE in message
    assert (
        "order still pending past the nominal deadline (a market holiday can cause this); "
        "inspect it in Alpaca before rerunning"
    ) in message
    assert all(cid in message for cid in _ids(march))
    assert "cancel" not in message.lower()
    assert world.reports()[-1].failed_stage == "settle"
    assert not any(call.endswith(ACCOUNT_PATH) for call in world.alpaca.calls)
    assert world.alpaca.posted == _ids(march)


def test_an_acknowledged_order_not_found_is_inspect_in_alpaca(world: G100World) -> None:
    march = world.run()
    gone = _ids(march)[0]
    del world.alpaca.orders[gone]

    with pytest.raises(G100RefusedError, match=INSPECT) as refused:
        world.run(APRIL_EVENING)

    assert gone in str(refused.value)
    assert "acknowledged but not found" in str(refused.value)
    assert world.alpaca.posted == _ids(march)


def _foreign_fill(cid: str) -> dict[str, Any]:
    return {
        "id": f"b-{cid}",
        "client_order_id": cid,
        "status": "filled",
        "symbol": "QQQ",
        "side": "buy",
        "qty": "1",
        "filled_qty": "1",
        "filled_avg_price": "100.0",
        "filled_at": APRIL_FILL.isoformat(),
        "asset_class": "us_equity",
    }


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(lambda cid: {"client_order_id": cid, "asset_class": "crypto"}, id="bad-body"),
        pytest.param(_foreign_fill, id="mismatched-fill"),
    ],
)
def test_an_order_data_error_is_inspect_in_alpaca(world: G100World, body) -> None:
    march = world.run()
    bad = _ids(march)[0]
    world.alpaca.lookup_bodies[bad] = body(bad)

    with pytest.raises(G100RefusedError, match=INSPECT) as refused:
        world.run(APRIL_EVENING)

    assert f"{bad} (order data error" in str(refused.value)


@pytest.mark.parametrize("raised", [KeyboardInterrupt(), RuntimeError("socket died")])
def test_settle_reconciles_an_interrupted_submission(
    world: G100World, raised: BaseException
) -> None:
    world.alpaca.post_error = raised
    with pytest.raises(type(raised)):
        world.run()
    world.alpaca.post_error = None
    planned = world.reports()[0].planned_client_order_ids

    with pytest.raises(G100RefusedError, match="pending until its opening-auction fill"):
        world.run(APRIL_MIDDAY, **FEB_DRY)  # not found, but before the deadline: may still appear

    world.answer(True)
    april = world.run(APRIL_EVENING)

    fills = _fills(world)
    assert {fills[cid].status for cid in planned} == {FillStatus.NOT_SUBMITTED}
    assert {fills[cid].broker_order_id for cid in planned} == {None}
    assert april.status is G100Status.SUBMITTED


def test_a_run_settles_an_intent_file_left_by_a_hard_kill(world: G100World) -> None:
    world.alpaca.kill_after_posts = 1
    with pytest.raises(HardKill):
        world.run()
    placed = world.alpaca.posted[0]
    [intent] = world.reports()  # the intent is the only record
    assert intent.status is G100Status.INTERRUPTED
    planned = intent.planned_client_order_ids
    assert len(planned) > 1
    world.alpaca.killed = False  # a new process
    world.alpaca.kill_after_posts = None
    world.alpaca.fill(placed, 100.0, APRIL_FILL)
    world.answer(True)

    april = world.run(APRIL_EVENING)

    fills = _fills(world)
    assert set(fills) >= set(planned)
    assert (fills[placed].status, fills[placed].avg_price) == (FillStatus.FILLED, 100.0)
    assert {fills[cid].status for cid in planned if cid != placed} == {FillStatus.NOT_SUBMITTED}
    assert april.status is G100Status.SUBMITTED


def test_rejected_legs_are_never_looked_up(world: G100World) -> None:
    world.alpaca.reject_sides = {"buy"}
    world.run()
    world.alpaca.reject_sides = set()
    world.answer(True)

    april = world.run(APRIL_EVENING)

    assert world.alpaca.looked_up == []
    assert april.status is G100Status.SUBMITTED


def test_an_unrecognised_broker_state_counts_as_pending(world: G100World) -> None:
    march = world.run()
    world.alpaca.finish(_ids(march)[0], "held")
    for cid in _ids(march)[1:]:
        world.alpaca.fill(cid, 100.0, APRIL_FILL)

    with pytest.raises(G100RefusedError, match="still pending") as refused:
        world.run(APRIL_MIDDAY, **FEB_DRY)

    assert _ids(march)[0] in str(refused.value)
    assert set(_fills(world)) == set(_ids(march)[1:])
