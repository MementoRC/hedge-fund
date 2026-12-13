"""One account, many roots: the per-account cycle lock and the adoption guard of an empty root."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from hedge_fund.adapters.account.file_lock import account_lock
from hedge_fund.domain.account import AccountSnapshot, Adoption
from hedge_fund.domain.cycle import CycleOptions, CycleOutcome, CycleReport
from hedge_fund.domain.orders import Holding
from hedge_fund.ports.lock import CycleLockedError
from hedge_fund.services.cycle import AdoptionRequiredError, PendingOrdersError, run_cycle
from tests.cycle_world import AS_OF, EVENING, TODAY, Clock, World
from tests.fakes import (
    InMemoryAdoptionStore,
    InMemorySnapshotStore,
    ScriptedApprovalGate,
    ScriptedBroker,
)

ACCOUNT = "acct-1"
HELD = (Holding(ticker="ZZZ", shares=100),)
DRY = CycleOptions(dry_run=True)


def _world(
    tmp_path: Path,
    *,
    holdings: tuple[Holding, ...] = (),
    open_orders: int = 0,
    account_id: str | None = ACCOUNT,
) -> World:
    broker = ScriptedBroker(holdings=holdings, account_id=account_id, open_order_count=open_orders)
    return World(
        broker=broker,
        adoption=InMemoryAdoptionStore(),
        account_lock=account_lock(tmp_path / "state" / "locks"),
    )


def _run(world: World, options: CycleOptions | None = None) -> CycleReport:
    return run_cycle(
        world.deps,
        as_of=AS_OF,
        today=TODAY,
        options=options or CycleOptions(),
        now=Clock(EVENING),
    )


def _nothing_written(world: World) -> None:
    assert world.broker.submitted == []
    assert world.snapshot_store.saved == []
    assert world.report_store.saved == []
    assert world.adoption is not None
    assert world.adoption.saved == {}


# --- the lock is per account -------------------------------------------------------------


def test_two_roots_on_one_account_exclude_each_other(tmp_path: Path) -> None:
    first, second = _world(tmp_path), _world(tmp_path)  # two roots: separate stores
    with (
        account_lock(tmp_path / "state" / "locks")(ACCOUNT).hold(),
        pytest.raises(CycleLockedError, match=ACCOUNT),
    ):
        _run(second)
    assert second.broker.submitted == []
    assert second.report_store.saved == []
    assert _run(first).outcome is CycleOutcome.SUBMITTED  # the lock was released


def test_roots_on_different_accounts_do_not_exclude_each_other(tmp_path: Path) -> None:
    mine, other = _world(tmp_path), _world(tmp_path, account_id="acct-2")
    with account_lock(tmp_path / "state" / "locks")("acct-2").hold():
        assert _run(mine).outcome is CycleOutcome.SUBMITTED
    assert other.broker.submitted == []


def test_the_account_lock_is_released_when_the_cycle_raises(tmp_path: Path) -> None:
    world = _world(tmp_path)
    world.broker.positions_error = RuntimeError("down")  # raised by the guard, lock held
    with pytest.raises(RuntimeError, match="down"):
        _run(world)
    with account_lock(tmp_path / "state" / "locks")(ACCOUNT).hold():
        pass


def test_a_broker_that_reports_no_account_id_refuses_the_live_cycle(tmp_path: Path) -> None:
    world = _world(tmp_path, account_id=None)
    with pytest.raises(ValueError, match="no account id"):
        _run(world)
    _nothing_written(world)


def test_a_dry_run_takes_no_account_lock_and_reads_no_account_id(tmp_path: Path) -> None:
    world = _world(tmp_path, holdings=HELD)
    with account_lock(tmp_path / "state" / "locks")(ACCOUNT).hold():
        assert _run(world, DRY).outcome is CycleOutcome.DRY_RUN


# --- an empty root over a busy account ---------------------------------------------------


def test_a_busy_account_with_an_empty_root_is_refused_naming_the_flag(tmp_path: Path) -> None:
    world = _world(tmp_path, holdings=HELD)
    with pytest.raises(AdoptionRequiredError, match="--adopt-account"):
        _run(world)
    _nothing_written(world)


def test_open_orders_alone_also_refuse_an_empty_root(tmp_path: Path) -> None:
    world = _world(tmp_path, open_orders=2)
    with pytest.raises(AdoptionRequiredError, match="--adopt-account"):
        _run(world)
    _nothing_written(world)


def test_the_refusal_names_the_account_and_what_it_found(tmp_path: Path) -> None:
    world = _world(tmp_path, holdings=HELD, open_orders=3)
    with pytest.raises(AdoptionRequiredError) as raised:
        _run(world)
    message = str(raised.value)
    assert ACCOUNT in message
    assert "1 position(s)" in message
    assert "3 open order(s)" in message


def test_the_flag_records_the_adoption_and_the_run_proceeds(tmp_path: Path) -> None:
    world = _world(tmp_path, holdings=HELD)
    report = _run(world, CycleOptions(adopt_account=True))
    assert report.outcome is CycleOutcome.SUBMITTED
    assert world.adoption is not None
    assert world.adoption.saved == {ACCOUNT: Adoption(account_id=ACCOUNT, adopted_at=EVENING)}


def test_an_adopted_root_needs_no_flag_next_time(tmp_path: Path) -> None:
    world = _world(tmp_path, holdings=HELD)
    assert world.adoption is not None
    world.adoption.saved[ACCOUNT] = Adoption(account_id=ACCOUNT, adopted_at=EVENING)
    assert _run(world).outcome is CycleOutcome.SUBMITTED


def test_the_flag_is_not_implied_by_a_run_that_was_refused(tmp_path: Path) -> None:
    world = _world(tmp_path, holdings=HELD)
    with pytest.raises(AdoptionRequiredError):
        _run(world)
    with pytest.raises(AdoptionRequiredError):
        _run(world)


def test_the_flag_never_overwrites_an_earlier_marker(tmp_path: Path) -> None:
    world = _world(tmp_path, holdings=HELD)
    assert world.adoption is not None
    earlier = Adoption(account_id=ACCOUNT, adopted_at=datetime(2026, 1, 1, tzinfo=UTC))
    world.adoption.saved[ACCOUNT] = earlier
    assert _run(world, CycleOptions(adopt_account=True)).outcome is CycleOutcome.SUBMITTED
    assert world.adoption.saved == {ACCOUNT: earlier}


def test_a_fresh_flat_account_with_an_empty_root_is_not_refused(tmp_path: Path) -> None:
    world = _world(tmp_path)
    assert _run(world).outcome is CycleOutcome.SUBMITTED
    assert world.adoption is not None
    assert world.adoption.saved == {}


def test_a_root_with_snapshot_history_is_not_refused(tmp_path: Path) -> None:
    world = _world(tmp_path, holdings=HELD)
    world.snapshot_store = InMemorySnapshotStore(
        [
            AccountSnapshot(
                as_of=date(2026, 9, 29),
                observed_at=datetime(2026, 9, 29, 22, 0, tzinfo=UTC),
                equity=1_000_000.0,
                holdings=(),
            )
        ]
    )
    assert _run(world).outcome is CycleOutcome.SUBMITTED


def test_a_root_with_a_live_report_is_not_refused(tmp_path: Path) -> None:
    world = _world(tmp_path)
    assert _run(world).outcome is CycleOutcome.SUBMITTED  # leaves a live report in this root
    world.snapshot_store.saved.clear()  # so the report alone is the history
    world.broker.holdings = HELD
    world.gate = ScriptedApprovalGate([True])
    later = run_cycle(
        world.deps,
        as_of=AS_OF,
        today=TODAY,
        options=CycleOptions(),
        now=Clock(EVENING + timedelta(minutes=5)),
    )
    assert later.outcome is CycleOutcome.SUBMITTED


def test_an_unreadable_report_counts_as_history(tmp_path: Path) -> None:
    world = _world(tmp_path, holdings=HELD)
    world.report_store.unreadable["2026-09-29_220000.json"] = "JSONDecodeError: x"
    # the guard stands aside; the open-orders check then fails closed on the unreadable file
    with pytest.raises(PendingOrdersError, match="unreadable"):
        _run(world)


def test_a_dry_run_report_is_not_history(tmp_path: Path) -> None:
    world = _world(tmp_path, holdings=HELD)
    assert _run(world, DRY).outcome is CycleOutcome.DRY_RUN
    assert world.report_store.saved != []  # the dry run left its report in the root
    with pytest.raises(AdoptionRequiredError, match="--adopt-account"):
        _run(world)


def test_a_dry_run_is_never_guarded(tmp_path: Path) -> None:
    world = _world(tmp_path, holdings=HELD)
    assert _run(world, DRY).outcome is CycleOutcome.DRY_RUN
    assert world.adoption is not None
    assert world.adoption.saved == {}
