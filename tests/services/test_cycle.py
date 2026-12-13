"""Layer 6d pipeline cycle: one paper-trading run over fakes, and its audit report."""

from __future__ import annotations

import dataclasses
import functools
import math
import re
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from typing import Any, NoReturn

import pandas as pd
import pytest

from hedge_fund.domain.account import AccountSnapshot
from hedge_fund.domain.approval import ApprovalStatus
from hedge_fund.domain.cycle import CycleOptions, CycleOutcome, CycleReport
from hedge_fund.domain.execution import SubmitStatus
from hedge_fund.domain.ledger import Fill, FillStatus, OrderState, OrderStatus, Split
from hedge_fund.domain.macro import MACRO_SERIES, RATE_SERIES, RISKOFF_SERIES
from hedge_fund.domain.orders import Holding, OrderAction, OrderPlan
from hedge_fund.domain.portfolio import Position, TargetPortfolio
from hedge_fund.domain.research import Rating, ResearchResult, Verdict
from hedge_fund.domain.risk import NavPoint
from hedge_fund.domain.scores import ScoreResult
from hedge_fund.domain.shortlist import Side
from hedge_fund.engine.orders import OrderParams
from hedge_fund.engine.portfolio.alpha import AlphaParams
from hedge_fund.engine.portfolio.correlation import CorrelationParams
from hedge_fund.engine.portfolio.optimize import OptimizeParams
from hedge_fund.engine.portfolio.risk_model import RiskParams
from hedge_fund.engine.research.conviction import ConvictionParams
from hedge_fund.engine.risk.breakers import BreakerParams
from hedge_fund.engine.risk.limits import DEFAULT_LIMITS, RiskLimits
from hedge_fund.engine.shortlist.select import ShortlistParams
from hedge_fund.ports.account import SnapshotStoreError
from hedge_fund.ports.broker import BrokerError, OrderDataError
from hedge_fund.ports.data import DataProviderError
from hedge_fund.ports.macro import MacroProviderError
from hedge_fund.services import cycle
from hedge_fund.services.cycle import (
    PendingOrdersError,
    ReportSaveError,
    SubmissionWindowError,
    run_cycle,
)
from hedge_fund.services.portfolio import build_portfolio, fetch_benchmark
from hedge_fund.services.risk import assess_portfolio
from hedge_fund.services.settle import SettleDeps, run_settle
from hedge_fund.services.snapshots import LOOKBACK_ROWS, build_snapshot, calendar_window
from tests.cycle_world import (
    AS_OF,
    EVENING,
    FRAME,
    HELD_OUTSIDE,
    LOOSE_LIMITS,
    MACRO,
    SECTORS,
    SESSION,
    TODAY,
    WEEKEND,
    Clock,
    World,
    shorts,
    universe,
)
from tests.factories import make_passing_facts
from tests.fakes import (
    FakeFundamentalsProvider,
    FakeMacroProvider,
    FakeProvider,
    InMemoryBreakerResetStore,
    InMemoryFillStore,
    InMemoryReportStore,
    InMemorySettlementStore,
    InMemorySnapshotStore,
    ScriptedApprovalGate,
    ScriptedBroker,
    ScriptedResearcher,
    StaticOpeningBalance,
    not_found,
)

EQUITY = 1_000_000.0
DRY = CycleOptions(dry_run=True)


def _run(
    world: World,
    *,
    options: CycleOptions | None = None,
    as_of: date = AS_OF,
    today: date = TODAY,
    now: Clock | None = None,
) -> CycleReport:
    return run_cycle(
        world.deps,
        as_of=as_of,
        today=today,
        options=options or CycleOptions(),
        now=now or Clock(EVENING),
    )


def _read(day: date, equity: float) -> AccountSnapshot:
    """A stored account read for ``day``, taken at 22:00 UTC."""
    return AccountSnapshot(
        as_of=day,
        observed_at=datetime(day.year, day.month, day.day, 22, 0, tzinfo=UTC),
        equity=equity,
        holdings=(),
    )


def _halting_store() -> InMemorySnapshotStore:
    """Yesterday's equity 3% above today's 1,000,000: the daily-loss breaker trips."""
    return InMemorySnapshotStore([_read(AS_OF - timedelta(days=1), 1_030_000.0)])


def _current(now: datetime = EVENING, *, as_of: date = AS_OF) -> AccountSnapshot:
    return AccountSnapshot(as_of=as_of, observed_at=now, equity=EQUITY, holdings=())


LONG_SHORT = (Holding(ticker="T0", shares=10), Holding(ticker=HELD_OUTSIDE, shares=-5))


def _rearmed_store() -> InMemorySnapshotStore:
    """Tripped on Aug 2 holding LONG_SHORT, flat from Aug 3, re-armed on Aug 31 (Aug 3 + 28
    days) at 1,000,000: 8.3% under the all-time peak, level with the re-based one."""
    held = [
        dataclasses.replace(_read(date(2026, 8, 1), 1_090_000.0), holdings=LONG_SHORT),
        dataclasses.replace(_read(date(2026, 8, 2), EQUITY), holdings=LONG_SHORT),
    ]
    flat = [
        _read(day, EQUITY) for day in (date(2026, 8, 3), date(2026, 8, 31), AS_OF - timedelta(1))
    ]
    return InMemorySnapshotStore([*held, *flat])


def _untouched(world: World) -> None:
    """No data, research, approval or broker write happened."""
    assert world.prices.closes_calls == []
    assert world.prices.sectors_calls == []
    assert world.fundamentals.calls == []
    assert world.researcher.calls == []
    assert world.gate.summaries == []
    assert world.broker.submitted == []


# --- step 0: inputs ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "as_of",
    [
        pytest.param(date(2026, 9, 29), id="before-the-previous-weekday"),
        pytest.param(date(2026, 10, 2), id="after-today"),
    ],
)
def test_an_as_of_that_is_not_live_fails_before_any_broker_read(as_of: date) -> None:
    world = World(broker=ScriptedBroker(account_error=AssertionError("broker was read")))
    with pytest.raises(ValueError, match=f"as_of {as_of} is not live"):
        _run(world, as_of=as_of)
    [report] = world.report_store.saved
    assert (report.outcome, report.failed_stage) == (CycleOutcome.ERROR, "inputs")
    assert report.error is not None
    assert report.error.startswith(f"ValueError: as_of {as_of} is not live")
    assert report.account is None
    assert world.snapshot_store.saved == []
    _untouched(world)


def test_k_below_min_valid_fails_before_any_broker_read() -> None:
    # Audit G7: k=1 < min_valid=2 makes every verdict INSUFFICIENT, so the target is empty and
    # the plan exits every holding.
    world = World(broker=ScriptedBroker(account_error=AssertionError("broker was read")))
    with pytest.raises(ValueError, match=r"k=1 is below min_valid=2"):
        _run(world, options=CycleOptions(k=1))
    [report] = world.report_store.saved
    assert (report.outcome, report.failed_stage) == (CycleOutcome.ERROR, "inputs")
    assert report.account is None
    assert world.snapshot_store.saved == []
    _untouched(world)


def test_k_equal_to_min_valid_is_accepted() -> None:
    world = World(snapshot_store=_halting_store())
    report = _run(world, options=CycleOptions(k=2))
    assert report.outcome is CycleOutcome.HALTED_PREFLIGHT


def test_a_previous_weekday_as_of_after_the_open_fails_before_any_broker_read() -> None:
    # Audit G3: Wed closed at 100; a Thursday run after the open must not re-date its moving
    # equity as Wednesday's, or nav_history would let it replace the 100 point.
    stored = [
        _read(date(2026, 9, 28), 95.0),
        _read(date(2026, 9, 29), 95.0),
        dataclasses.replace(
            _read(AS_OF, 100.0), observed_at=datetime(2026, 9, 30, 12, 0, tzinfo=UTC)
        ),
    ]
    world = World(
        broker=ScriptedBroker(account_error=AssertionError("broker was read")),
        snapshot_store=InMemorySnapshotStore(stored),
    )
    after_open = datetime(2026, 10, 1, 13, 30, tzinfo=UTC)  # Thu 09:30:00 EDT
    with pytest.raises(ValueError, match=rf"as_of {AS_OF} is not live: .*opened at 09:30"):
        _run(world, now=Clock(after_open))
    assert world.snapshot_store.saved == stored
    _untouched(world)


def test_a_previous_weekday_as_of_after_the_open_fails_in_a_dry_run_and_any_time() -> None:
    after_open = datetime(2026, 10, 1, 20, 0, tzinfo=UTC)
    for options in (DRY, CycleOptions(any_time=True)):
        world = World(broker=ScriptedBroker(account_error=AssertionError("broker was read")))
        with pytest.raises(ValueError, match="use as_of 2026-10-01"):
            _run(world, options=options, now=Clock(after_open))


def test_a_previous_weekday_as_of_before_the_open_still_works() -> None:
    world = World(snapshot_store=_halting_store())
    before_open = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)  # Thu 08:00 EDT
    report = _run(world, now=Clock(before_open))
    assert report.outcome is CycleOutcome.HALTED_PREFLIGHT
    assert report.as_of == AS_OF


@pytest.mark.parametrize(
    "as_of",
    [pytest.param(AS_OF, id="previous-weekday"), pytest.param(TODAY, id="today")],
)
def test_the_live_bounds_are_inclusive(as_of: date) -> None:
    world = World(snapshot_store=_halting_store())
    world.snapshot_store.saved[0] = _read(as_of - timedelta(days=1), 1_030_000.0)
    report = _run(world, as_of=as_of)
    assert report.outcome is CycleOutcome.HALTED_PREFLIGHT
    assert report.as_of == as_of


# --- steps 1-3: account, nav, preflight --------------------------------------------------


def test_a_daily_loss_halts_before_any_data_or_research() -> None:
    world = World(snapshot_store=_halting_store())
    report = _run(world)
    assert report.outcome is CycleOutcome.HALTED_PREFLIGHT
    assert (report.failed_stage, report.error) == (None, None)
    assert report.account == _current()
    assert world.snapshot_store.saved == [_halting_store().saved[0], _current()]
    assert world.report_store.saved == [report]
    assert report.shortlist is None
    assert report.plan is None
    _untouched(world)


def test_a_latched_flat_book_cools_down_before_any_data_or_research() -> None:
    # Peak 1,090,000 two days ago, flat since: tripped at 8.3% on a flat book, so it cools down.
    reads = [_read(AS_OF - timedelta(days=2), 1_090_000.0), _read(AS_OF - timedelta(1), EQUITY)]
    world = World(snapshot_store=InMemorySnapshotStore(reads))
    report = _run(world)
    assert report.outcome is CycleOutcome.HALTED_COOLDOWN
    assert (report.failed_stage, report.error, report.plan) == (None, None, None)
    _untouched(world)


def test_a_dry_run_of_a_latched_flat_book_cools_down() -> None:
    reads = [_read(AS_OF - timedelta(days=2), 1_090_000.0), _read(AS_OF - timedelta(1), EQUITY)]
    world = World(snapshot_store=InMemorySnapshotStore(reads))
    report = _run(world, options=DRY)
    assert report.outcome is CycleOutcome.HALTED_COOLDOWN
    assert (report.failed_stage, report.error, report.plan) == (None, None, None)
    _untouched(world)


def test_a_rearmed_latch_passes_the_preflight() -> None:
    world = World(snapshot_store=_rearmed_store())
    report = _run(world, options=DRY)
    assert report.outcome is CycleOutcome.DRY_RUN
    assert report.verdict is not None
    assert report.verdict.halt is False  # not BLOCKED_HALT against the all-time peak
    assert report.verdict.breakers.drawdown == 0.0
    assert report.plan is not None
    assert report.plan.blocked is None


# --- the terminal latch and the human reset ----------------------------------------------


def _terminal_store(*, high_on: int = 2, reads_from: int | None = None) -> InMemorySnapshotStore:
    """A flat book 1,400,000 ``high_on`` days ago, 1,000,000 yesterday: 28.6% under the high."""
    reads = [_read(AS_OF - timedelta(days=high_on), 1_400_000.0)]
    if reads_from is not None:
        reads.insert(0, _read(AS_OF - timedelta(days=reads_from), 2_000_000.0))
    reads.append(_read(AS_OF - timedelta(days=1), EQUITY))
    return InMemorySnapshotStore(reads)


def test_a_terminal_latch_marks_the_cooldown_report() -> None:
    world = World(snapshot_store=_terminal_store())
    report = _run(world)
    assert report.outcome is CycleOutcome.HALTED_COOLDOWN
    assert report.terminal is True


def test_a_terminal_latch_marks_the_flatten_report() -> None:
    held = [
        dataclasses.replace(_read(AS_OF - timedelta(days=2), 1_400_000.0), holdings=LONG_SHORT),
        dataclasses.replace(_read(AS_OF - timedelta(days=1), EQUITY), holdings=LONG_SHORT),
    ]
    world = World(
        broker=ScriptedBroker(holdings=LONG_SHORT), snapshot_store=InMemorySnapshotStore(held)
    )
    report = _run(world)
    assert report.outcome is CycleOutcome.FLATTENED_BREAKER
    assert report.terminal is True


def test_a_same_date_read_with_higher_equity_does_not_erase_a_terminal_trip() -> None:
    dip = (
        dataclasses.replace(  # 21% under yesterday's, read at 12:00 UTC; the cycle reads 1,000,000
            _read(AS_OF, 790_000.0), observed_at=datetime(2026, 9, 30, 12, 0, tzinfo=UTC)
        )
    )
    store = InMemorySnapshotStore([_read(AS_OF - timedelta(days=1), 1_000_000.0), dip])
    report = _run(World(snapshot_store=store))
    assert report.outcome is CycleOutcome.HALTED_COOLDOWN
    assert report.terminal is True


def test_an_ordinary_cooldown_is_not_marked_terminal() -> None:
    reads = [_read(AS_OF - timedelta(days=2), 1_090_000.0), _read(AS_OF - timedelta(1), EQUITY)]
    report = _run(World(snapshot_store=InMemorySnapshotStore(reads)))
    assert report.outcome is CycleOutcome.HALTED_COOLDOWN
    assert report.terminal is False


def test_a_cycle_that_is_not_latched_is_not_terminal() -> None:
    report = _run(World(), options=DRY)
    assert report.terminal is False


def test_a_reset_after_a_terminal_latch_rearms_and_trades() -> None:
    reset = InMemoryBreakerResetStore([AS_OF - timedelta(days=1)])
    world = World(snapshot_store=_terminal_store(), reset_store=reset)
    report = _run(world, options=DRY)
    assert report.outcome is CycleOutcome.DRY_RUN
    assert report.terminal is False
    assert report.verdict is not None
    assert report.verdict.halt is False
    assert report.verdict.breakers.terminal is False
    assert report.plan is not None


def test_a_reset_before_a_later_breach_does_not_prevent_a_new_terminal_trip() -> None:
    # Reset three days ago; the book then fell from 1,400,000 (two days ago) to 1,000,000.
    store = _terminal_store(high_on=2, reads_from=6)
    reset = InMemoryBreakerResetStore([AS_OF - timedelta(days=3)])
    report = _run(World(snapshot_store=store, reset_store=reset))
    assert report.outcome is CycleOutcome.HALTED_COOLDOWN
    assert report.terminal is True


def test_the_reset_ignores_snapshots_dated_before_it() -> None:
    # Without the reset the 2,000,000 read six days ago would make the high; with it, the
    # high is 1,400,000 two days ago and the 28.6% drop is still terminal.
    store = _terminal_store(high_on=2, reads_from=6)
    reset = InMemoryBreakerResetStore([AS_OF - timedelta(days=3)])
    world = World(snapshot_store=store, reset_store=reset)
    assert _run(world).terminal is True
    reset.saved.append((AS_OF - timedelta(days=1), None))  # a newer reset starts at yesterday
    assert _run(World(snapshot_store=store, reset_store=reset), options=DRY).terminal is False


def test_a_reset_dated_after_as_of_is_not_in_force() -> None:
    reset = InMemoryBreakerResetStore([AS_OF + timedelta(days=1)])
    report = _run(World(snapshot_store=_terminal_store(), reset_store=reset))
    assert report.outcome is CycleOutcome.HALTED_COOLDOWN
    assert report.terminal is True


def test_without_a_reset_record_the_terminal_latch_is_unchanged() -> None:
    world = World(snapshot_store=_terminal_store(), reset_store=InMemoryBreakerResetStore())
    report = _run(world)
    assert report.outcome is CycleOutcome.HALTED_COOLDOWN
    assert report.terminal is True


# --- the drawdown latch: flatten and cooldown ---------------------------------------------

FLATTEN_IDS = [f"hf-{AS_OF}-T0-sell-10", f"hf-{AS_OF}-{HELD_OUTSIDE}-buy_to_cover-5"]


def _latched_store() -> InMemorySnapshotStore:
    """Peak 1,090,000 two days ago and 1,000,000 yesterday, holding LONG_SHORT: LATCHED."""
    return InMemorySnapshotStore(
        [
            dataclasses.replace(_read(AS_OF - timedelta(days=2), 1_090_000.0), holdings=LONG_SHORT),
            dataclasses.replace(_read(AS_OF - timedelta(days=1), EQUITY), holdings=LONG_SHORT),
        ]
    )


def _latched(**changes: Any) -> World:
    """A LATCHED world whose broker still holds LONG_SHORT (today's read is not flat)."""
    broker = changes.pop("broker", ScriptedBroker(holdings=LONG_SHORT))
    return World(broker=broker, snapshot_store=_latched_store(), **changes)


def test_a_latched_book_is_flattened_without_planning_or_the_gate() -> None:
    world = _latched()
    report = _run(world)
    assert report.outcome is CycleOutcome.FLATTENED_BREAKER
    assert (report.failed_stage, report.error) == (None, None)
    assert world.broker.submitted == FLATTEN_IDS
    assert world.gate.summaries == []
    assert (report.verdict, report.decision, report.shortlist) == (None, None, None)
    assert report.plan is not None
    assert report.plan.blocked is None
    assert [(o.ticker, o.action, o.shares) for o in report.plan.orders] == [
        ("T0", OrderAction.SELL, 10),
        (HELD_OUTSIDE, OrderAction.BUY_TO_COVER, 5),
    ]
    last = FRAME.iloc[-1]
    assert report.order_prices == {
        "T0": (float(last["T0"]), AS_OF),
        HELD_OUTSIDE: (float(last[HELD_OUTSIDE]), AS_OF),
    }
    assert report.execution is not None
    assert [r.status for r in report.execution.results] == [SubmitStatus.ACCEPTED] * 2
    window = AS_OF - timedelta(days=cycle.HELD_PRICE_DAYS)
    assert world.prices.closes_calls == [(("T0", HELD_OUTSIDE), window, AS_OF)]
    assert (world.researcher.calls, world.fundamentals.calls) == ([], [])


def test_a_latched_book_with_a_daily_loss_follows_the_latch() -> None:
    # Tripped at 8.2% on Sep 27; today is -2.9% on yesterday: the latch outranks the halt.
    reads = [
        dataclasses.replace(_read(date(2026, 9, 27), 1_100_000.0), holdings=LONG_SHORT),
        dataclasses.replace(_read(date(2026, 9, 28), 1_010_000.0), holdings=LONG_SHORT),
        dataclasses.replace(_read(date(2026, 9, 29), 1_030_000.0), holdings=LONG_SHORT),
    ]
    world = World(
        broker=ScriptedBroker(holdings=LONG_SHORT), snapshot_store=InMemorySnapshotStore(reads)
    )
    assert _run(world).outcome is CycleOutcome.FLATTENED_BREAKER
    assert world.broker.submitted == FLATTEN_IDS


def test_a_dry_run_of_a_latched_book_builds_the_flatten_and_submits_nothing() -> None:
    world = _latched()
    report = _run(world, options=DRY)
    assert report.outcome is CycleOutcome.DRY_RUN
    assert report.plan is not None
    assert len(report.plan.orders) == 2
    assert report.order_prices is not None
    assert set(report.order_prices) == {"T0", HELD_OUTSIDE}
    assert (world.broker.submitted, world.gate.summaries, world.broker.looked_up) == ([], [], [])
    assert report.execution is None
    assert world.snapshot_store.saved == _latched_store().saved


def test_a_closed_window_holds_the_flatten_for_the_next_cycle() -> None:
    world = _latched()
    report = _run(world, now=Clock(EVENING, EVENING, SESSION))
    assert report.outcome is CycleOutcome.HALTED_COOLDOWN
    assert (report.failed_stage, report.error, report.execution) == (None, None, None)
    assert report.plan is None  # the window is checked before any price is fetched
    assert world.broker.submitted == []
    assert world.prices.closes_calls == []


def test_a_window_that_closes_during_the_flatten_prep_holds_the_flatten() -> None:
    world = _latched()
    # the first window check (call 3) passes; the re-check before _execute sees the session
    report = _run(world, now=Clock(EVENING, EVENING, EVENING, SESSION))
    assert report.outcome is CycleOutcome.HALTED_COOLDOWN
    assert (report.failed_stage, report.error, report.execution) == (None, None, None)
    assert report.plan is not None  # prices were fetched and the plan built before the re-check
    assert world.broker.submitted == []


def test_a_closed_window_defers_the_flatten_even_without_a_held_price() -> None:
    world = _latched(prices=FakeProvider(_stale("T0", "2026-09-16"), SECTORS))
    report = _run(world, now=Clock(EVENING, EVENING, SESSION))
    assert report.outcome is CycleOutcome.HALTED_COOLDOWN
    assert (report.failed_stage, report.error) == (None, None)
    assert world.broker.submitted == []


def test_open_orders_from_an_earlier_cycle_hold_the_flatten_for_the_next_cycle() -> None:
    world = World()
    ids = _earlier_cycle(world)  # Tuesday: six opg orders queued; it saved a flat 1,000,000 read
    _open_at_broker(world, ids)
    world.snapshot_store.saved.insert(0, _read(PRIOR_AS_OF - timedelta(days=1), 1_090_000.0))
    world.broker.holdings = LONG_SHORT  # today's read is not flat
    report = _run(world, now=Clock(MORNING))
    assert report.outcome is CycleOutcome.HALTED_COOLDOWN
    assert (report.failed_stage, report.error) == (None, None)
    assert world.broker.submitted == []
    assert sorted(world.broker.looked_up) == sorted(ids)


def test_a_retry_on_the_same_as_of_reuses_the_flatten_ids() -> None:
    world = _latched()
    assert _run(world).outcome is CycleOutcome.FLATTENED_BREAKER
    world.broker.script = dict.fromkeys(FLATTEN_IDS, SubmitStatus.DUPLICATE)
    again = _run(world, now=Clock(EVENING + timedelta(minutes=5)))
    assert again.outcome is CycleOutcome.FLATTENED_BREAKER
    assert world.broker.submitted == FLATTEN_IDS * 2
    assert world.broker.looked_up == []  # its own ids are not "earlier" orders


def test_a_held_name_without_a_price_within_seven_days_fails_the_flatten() -> None:
    world = _latched(prices=FakeProvider(_stale("T0", "2026-09-16"), SECTORS))
    with pytest.raises(ValueError, match=re.escape("T0 (last close 2026-09-16)")):
        _run(world)
    [report] = world.report_store.saved
    assert (report.outcome, report.failed_stage) == (CycleOutcome.ERROR, "flatten")
    assert world.broker.submitted == []


@pytest.mark.parametrize(
    ("outcome", "status"),
    [
        pytest.param(SubmitStatus.REJECTED, "rejected: scripted rejection", id="rejected"),
        pytest.param(BrokerError("down"), "error: down", id="error"),
    ],
)
def test_a_failed_flatten_leg_raises_flatten_error(
    outcome: SubmitStatus | Exception, status: str
) -> None:
    world = _latched(broker=ScriptedBroker({FLATTEN_IDS[0]: outcome}, holdings=LONG_SHORT))
    with pytest.raises(cycle.FlattenError, match=re.escape(f"{FLATTEN_IDS[0]} ({status})")):
        _run(world)
    [report] = world.report_store.saved
    assert (report.outcome, report.failed_stage) == (CycleOutcome.ERROR, "flatten")
    assert report.error is not None
    assert report.error.startswith("FlattenError: 1 flatten order(s) failed: ")
    assert report.execution is not None
    assert world.broker.submitted == FLATTEN_IDS


def test_an_interrupted_flatten_records_its_planned_ids() -> None:
    world = _latched(
        broker=ScriptedBroker({FLATTEN_IDS[0]: KeyboardInterrupt()}, holdings=LONG_SHORT)
    )
    with pytest.raises(KeyboardInterrupt):
        _run(world)
    [report] = world.report_store.saved
    assert (report.outcome, report.failed_stage) == (CycleOutcome.INTERRUPTED, "flatten")
    assert (report.execution, report.execution_interrupted) == (None, True)
    assert report.planned_client_order_ids == tuple(FLATTEN_IDS)


def test_a_dry_run_halts_on_todays_read_without_saving_it() -> None:
    world = World(snapshot_store=_halting_store())
    report = _run(world, options=CycleOptions(dry_run=True))
    assert report.outcome is CycleOutcome.HALTED_PREFLIGHT
    assert report.dry_run is True
    assert world.snapshot_store.saved == _halting_store().saved
    _untouched(world)


def test_started_at_is_the_first_clock_read_and_the_account_the_second() -> None:
    first, second = EVENING, EVENING + timedelta(seconds=5)
    world = World(snapshot_store=_halting_store())
    report = _run(world, now=Clock(first, second))
    assert report.started_at == first
    assert report.account is not None
    assert report.account.observed_at == second


# --- failures: ERROR / INTERRUPTED reports, and the raise ---------------------------------


@pytest.mark.parametrize(
    ("world", "raised", "stage", "error"),
    [
        pytest.param(
            World(broker=ScriptedBroker(account_error=BrokerError("account down"))),
            BrokerError,
            "account",
            "BrokerError: account down",
            id="account",
        ),
        pytest.param(
            World(snapshot_store=InMemorySnapshotStore(fail_on_read=SnapshotStoreError("x.json"))),
            SnapshotStoreError,
            "nav",
            "SnapshotStoreError: x.json",
            id="nav",
        ),
        pytest.param(
            World(params=dataclasses.replace(World().params, breakers=BreakerParams(2.0))),
            ValueError,
            "preflight",
            "ValueError: daily_loss must satisfy 0 < daily_loss < 1, got 2.0",
            id="preflight",
        ),
    ],
)
def test_a_failing_stage_raises_and_saves_an_error_report(
    world: World, raised: type[Exception], stage: str, error: str
) -> None:
    with pytest.raises(raised):
        _run(world)
    [report] = world.report_store.saved
    assert report.outcome is CycleOutcome.ERROR
    assert (report.failed_stage, report.error) == (stage, error)
    assert report.as_of == AS_OF
    assert report.started_at == EVENING


def test_an_interrupt_raises_and_saves_an_interrupted_report() -> None:
    world = World(broker=ScriptedBroker(account_error=KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        _run(world)
    [report] = world.report_store.saved
    assert report.outcome is CycleOutcome.INTERRUPTED
    assert (report.failed_stage, report.error) == ("account", "KeyboardInterrupt: ")


# --- report save failures ----------------------------------------------------------------


def test_a_completed_cycle_whose_report_cannot_be_saved_raises_report_save_error() -> None:
    disk_full = OSError("disk full")
    world = World(snapshot_store=_halting_store(), report_store=InMemoryReportStore(fail=disk_full))
    with pytest.raises(ReportSaveError, match="could not be saved") as info:
        _run(world)
    assert info.value.report.outcome is CycleOutcome.HALTED_PREFLIGHT
    assert info.value.report.account == _current()
    assert info.value.__cause__ is disk_full


def test_a_submitted_cycle_whose_report_cannot_be_saved_still_carries_the_execution() -> None:
    disk_full = OSError("disk full")
    world = World(report_store=InMemoryReportStore(fail=disk_full))
    with pytest.raises(ReportSaveError, match="could not be saved") as info:
        _run(world)
    report = info.value.report
    assert report.outcome is CycleOutcome.SUBMITTED
    assert report.decision is not None
    assert report.decision.status is ApprovalStatus.APPROVED
    assert report.execution is not None
    submitted = [result.request.client_order_id for result in report.execution.results]
    assert submitted != []
    assert submitted == world.broker.submitted
    assert submitted == _ids(report.plan)
    assert info.value.__cause__ is disk_full


def test_a_failed_cycle_whose_report_cannot_be_saved_raises_the_original_error() -> None:
    world = World(
        broker=ScriptedBroker(account_error=BrokerError("account down")),
        report_store=InMemoryReportStore(fail=OSError("disk full")),
    )
    with pytest.raises(BrokerError, match="account down") as info:
        _run(world)
    assert info.value.__notes__ == ["the cycle report could not be saved: OSError: disk full"]


# --- steps 4-10: data to the order plan, in dry runs --------------------------------------


def _params(**changes: Any) -> Any:
    return dataclasses.replace(World().params, **changes)


def test_a_dry_run_builds_the_whole_plan_and_writes_no_account_state() -> None:
    world = World()
    report = _run(world, options=DRY)
    assert report.outcome is CycleOutcome.DRY_RUN
    assert (report.failed_stage, report.error) == (None, None)
    assert report.shortlist is not None
    assert {candidate.ticker for candidate in report.shortlist.candidates} == set(SECTORS)
    assert report.research is not None
    assert [name.verdict for name in report.research.names] == [Verdict.CONFIRM] * 6
    assert report.research_reused is False
    assert report.target is not None
    assert {position.ticker for position in report.target.positions} == set(SECTORS)
    assert report.verdict is not None
    assert (report.verdict.approved, report.verdict.halt) == (True, False)
    last = FRAME.iloc[-1]
    assert report.order_prices == {
        ticker: (float(last[ticker]), AS_OF) for ticker in sorted(SECTORS)
    }
    assert report.plan is not None
    assert report.plan.blocked is None
    assert {order.ticker for order in report.plan.orders} == set(SECTORS)
    assert all(order.ref_price == float(last[order.ticker]) for order in report.plan.orders)
    assert (report.decision, report.execution) == (None, None)
    assert world.gate.summaries == []
    assert world.broker.submitted == []
    assert world.snapshot_store.saved == []
    assert world.research_store.saved == [report.research]
    assert world.report_store.saved == [report]


def test_the_same_as_of_reaches_every_stage() -> None:
    world = World()
    report = _run(world, options=DRY)
    assert [call[0] for call in world.prices.closes_calls] == [tuple(SECTORS), ("SPY",)]
    assert {call[2] for call in world.prices.closes_calls} == {AS_OF}
    assert {call[1] for call in world.researcher.calls} == {AS_OF}
    for stage in ("account", "shortlist", "research", "target", "verdict", "plan"):
        assert getattr(report, stage).as_of == AS_OF, stage


def test_unresolved_names_are_reported_and_only_priced_names_get_fundamentals() -> None:
    # NOSEC has no sector, NOPRICE has a sector but no closes, T0 has no CIK.
    prices = FakeProvider(FRAME, {**SECTORS, "NOPRICE": "Tech"})
    listed = universe({**SECTORS, "NOSEC": "Tech", "NOPRICE": "Tech"})
    ciks = {ticker: cik for ticker, cik in listed.ciks.items() if ticker != "T0"}
    world = World(prices=prices, universe=dataclasses.replace(listed, ciks=ciks))
    report = _run(world, options=DRY)
    assert report.price_unresolved == {"NOPRICE": "no_prices", "NOSEC": "no_sector"}
    assert report.fundamentals_unresolved == {"T0": "no_cik"}
    assert world.fundamentals.calls == [tuple(ticker for ticker in SECTORS if ticker != "T0")]


def test_select_shortlist_on_plan_data_is_the_shortlist_the_cycle_builds() -> None:
    world = World()
    report = _run(world, options=DRY)
    data = cycle.plan_data(world.deps, AS_OF)
    assert cycle.select_shortlist(world.deps, data) == report.shortlist


def test_run_cycle_reuses_the_planned_data_instead_of_recomputing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = _run(World(), options=DRY)
    world = World()
    data = cycle.plan_data(world.deps, AS_OF)

    def fail(deps: object, as_of: object) -> object:
        raise AssertionError("plan_data recomputed")

    monkeypatch.setattr(cycle, "plan_data", fail)
    report = run_cycle(
        world.deps,
        as_of=AS_OF,
        today=TODAY,
        options=DRY,
        now=Clock(EVENING),
        data=data,
    )
    assert report.shortlist == expected.shortlist
    assert report.price_unresolved == expected.price_unresolved
    assert report.fundamentals_unresolved == expected.fundamentals_unresolved


def test_plan_data_reports_unresolved_names_without_a_run() -> None:
    prices = FakeProvider(FRAME, {**SECTORS, "NOPRICE": "Tech"})
    listed = universe({**SECTORS, "NOSEC": "Tech", "NOPRICE": "Tech"})
    ciks = {ticker: cik for ticker, cik in listed.ciks.items() if ticker != "T0"}
    world = World(prices=prices, universe=dataclasses.replace(listed, ciks=ciks))
    data = cycle.plan_data(world.deps, AS_OF)
    assert data.price_unresolved == {"NOPRICE": "no_prices", "NOSEC": "no_sector"}
    assert data.fundamentals_unresolved == {"T0": "no_cik"}


def test_plan_data_fetches_the_macro_series_over_the_price_window() -> None:
    world = World()
    data = cycle.plan_data(world.deps, AS_OF)
    start = AS_OF - calendar_window(LOOKBACK_ROWS)
    assert world.macro.calls == [(MACRO_SERIES, start, AS_OF)]
    expected = MACRO.loc[pd.Timestamp(start) : pd.Timestamp(AS_OF)]
    pd.testing.assert_frame_equal(data.macro, expected, check_freq=False)


def test_a_fred_failure_fails_the_cycle_at_the_data_stage() -> None:
    world = World(macro=FakeMacroProvider(MACRO, error=MacroProviderError("fred is down")))
    with pytest.raises(MacroProviderError, match="fred is down"):
        _run(world, options=DRY)
    [report] = world.report_store.saved
    assert report.outcome is CycleOutcome.ERROR
    assert report.failed_stage == "data"
    assert report.error == "MacroProviderError: fred is down"
    assert world.researcher.calls == []


def _macro_variant(name: str) -> pd.DataFrame:
    frame = MACRO.copy()
    before = frame.index < pd.Timestamp(AS_OF)
    if name == "empty":
        return frame.iloc[0:0]
    if name == "all_nan":
        return frame.mask(frame.notna())
    if name == "rate_all_nan":
        frame[RATE_SERIES] = float("nan")
    elif name == "riskoff_all_nan":
        frame[RISKOFF_SERIES] = float("nan")
    elif name == "riskoff_missing":
        return frame.drop(columns=[RISKOFF_SERIES])
    elif name == "riskoff_only_from_as_of":
        frame.loc[before, RISKOFF_SERIES] = float("nan")
    elif name == "rate_all_inf":
        frame.loc[before, RATE_SERIES] = float("inf")
    elif name == "riskoff_inf_and_nan":
        frame.loc[before, RISKOFF_SERIES] = float("-inf")
        frame.iloc[0, frame.columns.get_loc(RISKOFF_SERIES)] = float("nan")
    elif name == "rate_too_short":
        frame.iloc[:-150, frame.columns.get_loc(RATE_SERIES)] = float("nan")
    elif name == "riskoff_constant":
        frame.loc[before, RISKOFF_SERIES] = 4.0
    return frame


@pytest.mark.parametrize(
    ("variant", "named"),
    [
        ("empty", "empty"),
        ("all_nan", RATE_SERIES),
        ("rate_all_nan", RATE_SERIES),
        ("riskoff_all_nan", RISKOFF_SERIES),
        ("riskoff_missing", RISKOFF_SERIES),
        ("riskoff_only_from_as_of", RISKOFF_SERIES),
        ("rate_all_inf", RATE_SERIES),
        ("riskoff_inf_and_nan", RISKOFF_SERIES),
        ("rate_too_short", RATE_SERIES),
        ("riskoff_constant", RISKOFF_SERIES),
    ],
)
def test_an_unusable_macro_frame_fails_the_cycle_at_the_data_stage(
    variant: str, named: str
) -> None:
    world = World(macro=FakeMacroProvider(_macro_variant(variant)))
    with pytest.raises(MacroProviderError, match=named):
        _run(world, options=DRY)
    [report] = world.report_store.saved
    assert report.outcome is CycleOutcome.ERROR
    assert report.failed_stage == "data"
    assert report.error is not None
    assert named in report.error
    assert world.researcher.calls == []


def test_a_macro_frame_lacking_a_required_column_fails_naming_it() -> None:
    class RawMacro:
        def series(self, ids: Sequence[str], start: date, end: date) -> pd.DataFrame:
            return MACRO.drop(columns=[RISKOFF_SERIES])  # unlike the fake, no reindex

    world = World(macro=RawMacro())
    with pytest.raises(MacroProviderError, match=RISKOFF_SERIES):
        cycle.plan_data(world.deps, AS_OF)


def test_a_macro_frame_with_usable_series_passes_the_data_stage() -> None:
    frame = MACRO.copy()
    frame.iloc[-1] = float("nan")  # the as_of row itself is cut, earlier rows suffice
    world = World(macro=FakeMacroProvider(frame))
    assert cycle.plan_data(world.deps, AS_OF).macro.shape[1] == len(MACRO_SERIES)


def test_the_shortlist_is_scored_with_the_macro_factors(monkeypatch: pytest.MonkeyPatch) -> None:
    world = World()
    data = cycle.plan_data(world.deps, AS_OF)
    real = cycle.score
    seen: list[ScoreResult] = []

    def recording(*args: Any, **kwargs: Any) -> ScoreResult:
        assert kwargs["macro"] is data.macro
        seen.append(real(*args, **kwargs))
        return seen[-1]

    monkeypatch.setattr(cycle, "score", recording)
    cycle.select_shortlist(world.deps, data)
    [result] = seen
    assert result.scores
    assert all(list(s.raw)[-2:] == ["rate_beta", "riskoff_beta"] for s in result.scores)


def test_a_held_name_missing_from_the_snapshot_is_fetched_and_traded_to_zero() -> None:
    world = World(broker=ScriptedBroker(holdings=(Holding(ticker=HELD_OUTSIDE, shares=100),)))
    report = _run(world, options=DRY)
    window = AS_OF - timedelta(days=14)
    assert world.prices.closes_calls[-1] == ((HELD_OUTSIDE,), window, AS_OF)
    assert report.order_prices is not None
    assert report.order_prices[HELD_OUTSIDE] == (float(FRAME[HELD_OUTSIDE].iloc[-1]), AS_OF)
    assert list(report.order_prices) == sorted([*SECTORS, HELD_OUTSIDE])
    assert report.plan is not None
    [exit_leg] = [order for order in report.plan.orders if order.ticker == HELD_OUTSIDE]
    assert (exit_leg.action, exit_leg.shares) == (OrderAction.SELL, 100)


def test_a_dotted_broker_symbol_matches_its_dash_target_and_is_not_traded() -> None:
    rename = {"T0": "T-0"}
    sectors = {rename.get(ticker, ticker): sector for ticker, sector in SECTORS.items()}
    script = {(rename.get(t, t), run): Rating.SELL for t in shorts() for run in range(5)}

    def world(holdings: tuple[Holding, ...]) -> World:
        return World(
            prices=FakeProvider(FRAME.rename(columns=rename), sectors),
            fundamentals=FakeFundamentalsProvider(make_passing_facts(list(sectors))),
            researcher=ScriptedResearcher(script, default=Rating.BUY),
            universe=universe(sectors),
            broker=ScriptedBroker(holdings=holdings),
        )

    first = _run(world(()), options=DRY).plan
    assert first is not None
    held = tuple(
        Holding(
            ticker="T.0" if order.ticker == "T-0" else order.ticker,
            shares=order.shares if order.action is OrderAction.BUY else -order.shares,
        )
        for order in first.orders
    )
    assert any(holding.ticker == "T.0" for holding in held)
    report = _run(world(held), options=DRY)
    assert report.outcome is not CycleOutcome.ERROR
    assert report.plan is not None
    assert report.plan.orders == ()
    assert report.plan.skipped["T-0"] == "band"


def _stale(column: str, last: str) -> Any:
    """FRAME with ``column``'s closes after ``last`` set to NaN."""
    frame = FRAME.copy()
    frame.loc[frame.index > last, column] = math.nan
    return frame


@pytest.mark.parametrize(
    ("frame", "holdings", "named"),
    [
        pytest.param(
            _stale(HELD_OUTSIDE, "2026-09-18"),
            (Holding(ticker="QQQ", shares=5), Holding(ticker=HELD_OUTSIDE, shares=10)),
            "QQQ (no finite close), ZZZ (last close 2026-09-18)",
            id="fetched-missing-and-stale",
        ),
        pytest.param(
            _stale("T0", "2026-09-16"),
            (Holding(ticker="T0", shares=10),),
            "T0 (last close 2026-09-16)",
            id="stale-snapshot-ticker",
        ),
    ],
)
def test_a_missing_or_stale_price_fails_closed_before_orders(
    frame: Any, holdings: tuple[Holding, ...], named: str
) -> None:
    world = World(prices=FakeProvider(frame, SECTORS), broker=ScriptedBroker(holdings=holdings))
    with pytest.raises(ValueError, match=re.escape(named)):
        _run(world, options=DRY)
    [report] = world.report_store.saved
    assert (report.outcome, report.failed_stage) == (CycleOutcome.ERROR, "prices")
    assert report.verdict is not None
    assert (report.order_prices, report.plan) == (None, None)


def test_held_prices_fetch_only_the_held_names_over_held_price_days() -> None:
    provider = FakeProvider(FRAME, SECTORS)
    prices = cycle._held_prices(provider, ["T0", HELD_OUTSIDE], as_of=AS_OF)
    window = AS_OF - timedelta(days=cycle.HELD_PRICE_DAYS)
    assert provider.closes_calls == [(("T0", HELD_OUTSIDE), window, AS_OF)]
    last = FRAME.iloc[-1]
    assert prices == {
        "T0": (float(last["T0"]), AS_OF),
        HELD_OUTSIDE: (float(last[HELD_OUTSIDE]), AS_OF),
    }


def test_held_prices_refuse_a_close_more_than_seven_days_old() -> None:
    provider = FakeProvider(_stale("T0", "2026-09-16"), SECTORS)
    with pytest.raises(ValueError, match=re.escape("T0 (last close 2026-09-16)")):
        cycle._held_prices(provider, ["T0"], as_of=AS_OF)


@pytest.mark.parametrize(
    ("changes", "options", "stage", "message"),
    [
        pytest.param(
            {"shortlist": ShortlistParams(per_sector=0)},
            DRY,
            "shortlist",
            "per_sector must be >= 1",
            id="shortlist",
        ),
        pytest.param(
            {"conviction": ConvictionParams(min_valid=0)},
            DRY,
            "research",
            "min_valid must be an int >= 1",
            id="conviction",
        ),
        pytest.param({}, CycleOptions(dry_run=True, k=0), "inputs", "k=0 is below", id="k"),
        pytest.param(
            {}, CycleOptions(dry_run=True, max_workers=0), "research", "max_workers", id="workers"
        ),
        pytest.param({"alpha": AlphaParams(ic=0.0)}, DRY, "portfolio", "ic must be", id="alpha"),
        pytest.param(
            {"risk": RiskParams(min_obs=1)}, DRY, "portfolio", "min_obs must satisfy", id="risk"
        ),
        pytest.param(
            {"correlation": CorrelationParams(max_rho=2.0)},
            DRY,
            "portfolio",
            "max_rho must satisfy",
            id="correlation",
        ),
        pytest.param(
            {"optimize": OptimizeParams(risk_aversion=0.0)},
            DRY,
            "portfolio",
            "risk_aversion must be > 0",
            id="optimize",
        ),
        pytest.param(
            {"limits": RiskLimits(gross=0.0)}, DRY, "risk", "gross must be > 0", id="limits"
        ),
        pytest.param(
            {"orders": OrderParams(no_trade_band=1.0)},
            DRY,
            "orders",
            "no_trade_band must satisfy",
            id="orders",
        ),
    ],
)
def test_each_param_set_and_option_reaches_its_stage(
    changes: dict[str, Any], options: CycleOptions, stage: str, message: str
) -> None:
    world = World(params=_params(**changes))
    with pytest.raises(ValueError, match=message):
        _run(world, options=options)
    [report] = world.report_store.saved
    assert (report.outcome, report.failed_stage) == (CycleOutcome.ERROR, stage)


def test_an_empty_universe_fails_in_the_data_stage() -> None:
    world = World(universe=universe({}))
    with pytest.raises(ValueError, match="no tickers requested"):
        _run(world, options=DRY)
    [report] = world.report_store.saved
    assert (report.outcome, report.failed_stage) == (CycleOutcome.ERROR, "data")


def test_provider_splits_reach_the_fundamentals_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    split = Split(ticker="T0", ex_date=date(2026, 8, 15), ratio=Fraction(4))
    prices = FakeProvider(FRAME, SECTORS, splits=[split])
    passed: list[Any] = []
    real = cycle.build_fundamentals_snapshot

    def spy(*args: Any, **kwargs: Any) -> Any:
        passed.append(kwargs["splits"])
        return real(*args, **kwargs)

    monkeypatch.setattr(cycle, "build_fundamentals_snapshot", spy)
    world = World(prices=prices)
    _run(world, options=DRY)
    assert passed == [(split,)]
    assert prices.splits_calls == [(tuple(SECTORS), AS_OF - cycle.SPLIT_LOOKBACK, AS_OF)]
    assert world.fundamentals.calls == [tuple(SECTORS)]


def test_a_failing_splits_fetch_fails_closed_in_the_data_stage() -> None:
    class NoSplits(FakeProvider):
        def splits(self, tickers: Sequence[str], start: date, end: date) -> tuple[Split, ...]:
            raise DataProviderError("splits down")

    world = World(prices=NoSplits(FRAME, SECTORS))
    with pytest.raises(DataProviderError, match="splits down"):
        _run(world, options=DRY)
    [report] = world.report_store.saved
    assert (report.outcome, report.failed_stage) == (CycleOutcome.ERROR, "data")
    assert world.fundamentals.calls == []
    assert world.researcher.calls == []
    assert world.broker.submitted == []


def test_breaker_params_reach_the_preflight() -> None:
    # 3% down trips the default 2.5% limit but not a 5% one, so the cycle goes on.
    world = World(snapshot_store=_halting_store(), params=_params(breakers=BreakerParams(0.05)))
    report = _run(world, options=DRY)
    assert report.outcome is CycleOutcome.DRY_RUN
    assert report.verdict is not None
    assert report.verdict.halt is False  # assess_portfolio got the same 5% breakers


def test_risk_params_and_nav_reach_the_portfolio_and_the_risk_check() -> None:
    # 295 rows: more than the ~283 the default lookback's calendar window would fetch.
    risk = RiskParams(lookback=295, min_obs=150)
    reads = [_read(AS_OF - timedelta(days=1), 1_020_000.0)]  # -2.0%: no halt
    world = World(snapshot_store=InMemorySnapshotStore(reads), params=_params(risk=risk))
    report = _run(world, options=DRY)
    provider = FakeProvider(FRAME, SECTORS)
    snapshot = build_snapshot(provider, list(SECTORS), AS_OF).snapshot
    benchmark = fetch_benchmark(provider, AS_OF, lookback_days=295)
    assert report.research is not None
    assert report.target == build_portfolio(report.research, snapshot, benchmark, risk=risk)
    nav = (NavPoint(AS_OF - timedelta(days=1), 1_020_000.0), NavPoint(AS_OF, EQUITY))
    expected = assess_portfolio(
        report.target, snapshot, benchmark, nav=nav, limits=LOOSE_LIMITS, risk=risk
    )
    assert report.verdict == expected
    assert report.verdict.breakers.daily_loss == pytest.approx(EQUITY / 1_020_000.0 - 1)


# --- step 6: research reuse --------------------------------------------------------------


def _stored(world: World) -> ResearchResult:
    """Run one dry cycle so the store holds today's research; forget the researcher calls.

    It starts a minute before the later cycles: the report store refuses a repeat second.
    """
    research = _run(world, options=DRY, now=Clock(EVENING - timedelta(minutes=1))).research
    assert research is not None
    world.researcher.calls.clear()
    return research


def test_matching_stored_research_is_reused_without_calling_the_researcher() -> None:
    world = World()
    stored = _stored(world)
    report = _run(world, options=DRY)
    assert world.researcher.calls == []
    assert report.research_reused is True
    assert report.research is stored
    assert world.research_store.saved == [stored]
    assert world.research_store.loaded == [AS_OF, AS_OF]


def _drop_last_name(result: ResearchResult) -> ResearchResult:
    return dataclasses.replace(result, names=result.names[:-1])


def _reverse_names(result: ResearchResult) -> ResearchResult:
    return dataclasses.replace(result, names=result.names[::-1])


def _with_error_run(result: ResearchResult) -> ResearchResult:
    first = result.names[0]
    failed = dataclasses.replace(first.runs[0], rating=None, error="RuntimeError: boom")
    name = dataclasses.replace(first, runs=(failed, *first.runs[1:]))
    return dataclasses.replace(result, names=(name, *result.names[1:]))


@pytest.mark.parametrize(
    ("change", "options"),
    [
        pytest.param(None, CycleOptions(dry_run=True, fresh_research=True), id="fresh-research"),
        pytest.param(None, CycleOptions(dry_run=True, k=2), id="k-mismatch"),
        pytest.param(_drop_last_name, DRY, id="changed-shortlist"),
        pytest.param(_reverse_names, DRY, id="reordered-shortlist"),
        pytest.param(_with_error_run, DRY, id="error-run"),
    ],
)
def test_research_reruns_and_is_saved_unless_it_matches(
    change: Callable[[ResearchResult], ResearchResult] | None, options: CycleOptions
) -> None:
    world = World()
    stored = _stored(world)
    if change is not None:
        world.research_store.saved = [change(stored)]
    report = _run(world, options=options)
    assert len(world.researcher.calls) == options.k * len(SECTORS)
    assert report.research_reused is False
    assert report.research is not None
    assert world.research_store.saved[-1] is report.research
    assert len(world.research_store.saved) == 2
    # The first cycle loaded (and found nothing); a fresh one does not even look.
    loads = [AS_OF] if options.fresh_research else [AS_OF, AS_OF]
    assert world.research_store.loaded == loads


# --- steps 11-13: submission window, approval, execution ----------------------------------

HELD = (Holding(ticker=HELD_OUTSIDE, shares=100),)  # sold first: a reducing leg


def _ids(plan: OrderPlan | None) -> list[str]:
    """``hf-<as_of>-<ticker>-<action>-<shares>`` per order, in plan (= submission) order."""
    assert plan is not None
    return [f"hf-{plan.as_of}-{o.ticker}-{o.action.value}-{o.shares}" for o in plan.orders]


@functools.cache
def _held_ids() -> tuple[str, ...]:
    """The client_order_ids of the plan for a book holding HELD (from one dry run)."""
    return tuple(_ids(_run(World(broker=ScriptedBroker(holdings=HELD)), options=DRY).plan))


class _SlowGate(ScriptedApprovalGate):
    """Approves, but the human answers only after the session window has opened."""

    def __init__(self, clock: Clock) -> None:
        super().__init__([True])
        self.clock = clock

    def confirm(self, summary: str) -> bool:
        self.clock.times = [SESSION]
        return super().confirm(summary)


def test_an_approved_plan_is_submitted() -> None:
    world = World()
    report = _run(world)
    assert report.outcome is CycleOutcome.SUBMITTED
    assert (report.failed_stage, report.error) == (None, None)
    assert report.decision is not None
    assert report.decision.status is ApprovalStatus.APPROVED
    assert len(world.gate.summaries) == 1
    assert world.broker.submitted == _ids(report.plan)
    assert all(client_id.startswith("hf-2026-09-30-") for client_id in world.broker.submitted)
    assert report.execution is not None
    assert [result.status for result in report.execution.results] == [SubmitStatus.ACCEPTED] * 6
    assert (report.execution_interrupted, report.planned_client_order_ids) == (False, ())
    assert world.snapshot_store.saved == [report.account]
    assert world.report_store.saved == [report]


VOL_LIMITS = RiskLimits(vol=0.01, name_risk=1.0, factor_share=1.0)  # the seeded book exceeds it


def test_a_cycle_blocked_for_vol_without_the_scale_down_is_approved_with_it() -> None:
    off = World(params=_params(limits=VOL_LIMITS, fit_to_limits=False))
    blocked = _run(off)
    assert blocked.outcome is CycleOutcome.BLOCKED
    assert blocked.verdict is not None
    assert [v.check for v in blocked.verdict.violations] == ["vol"]
    assert blocked.risk_fit is None

    on = World(params=_params(limits=VOL_LIMITS))
    report = _run(on)
    assert report.outcome is CycleOutcome.SUBMITTED
    assert report.verdict is not None
    assert report.verdict.approved is True
    assert report.verdict.breakdown.total_vol <= VOL_LIMITS.vol * (1 - 0.02) + 1e-12
    assert report.risk_fit is not None
    assert (report.risk_fit.fits, report.risk_fit.clipped) == (True, ())
    assert report.risk_fit.scale < 1.0
    assert blocked.target is not None
    assert report.target is not None
    assert report.target.gross == pytest.approx(blocked.target.gross * report.risk_fit.scale)
    assert on.broker.submitted == _ids(report.plan)


def test_the_margin_reaches_the_scale_down() -> None:
    tight = _run(World(params=_params(limits=VOL_LIMITS, fit_margin=0.2)), options=DRY)
    loose = _run(World(params=_params(limits=VOL_LIMITS, fit_margin=0.0)), options=DRY)
    assert tight.risk_fit is not None
    assert loose.risk_fit is not None
    assert tight.risk_fit.scale == pytest.approx(loose.risk_fit.scale * 0.8)


@pytest.mark.parametrize(
    ("world", "outcome", "status"),
    [
        pytest.param(
            World(gate=ScriptedApprovalGate([False])),
            CycleOutcome.REJECTED,
            ApprovalStatus.REJECTED,
            id="rejected",
        ),
        pytest.param(
            World(params=_params(limits=DEFAULT_LIMITS)),  # the seeded book breaks name_risk
            CycleOutcome.BLOCKED,
            ApprovalStatus.BLOCKED,
            id="blocked-by-the-veto",
        ),
        pytest.param(
            World(researcher=ScriptedResearcher()),  # every run Hold: NEUTRAL, an empty book
            CycleOutcome.NOTHING_TO_DO,
            ApprovalStatus.NOTHING_TO_DO,
            id="nothing-to-do",
        ),
    ],
)
def test_a_plan_that_is_not_approved_is_never_submitted(
    world: World, outcome: CycleOutcome, status: ApprovalStatus
) -> None:
    report = _run(world)
    assert report.outcome is outcome
    assert report.decision is not None
    assert report.decision.status is status
    assert world.broker.submitted == []
    assert report.execution is None
    assert len(world.gate.summaries) == (1 if status is ApprovalStatus.REJECTED else 0)


def test_inside_the_session_window_the_gate_is_never_called() -> None:
    world = World()
    # started_at and the account read at 18:00 EDT; the window check reads 10:00 EDT.
    with pytest.raises(SubmissionWindowError, match="opg orders must be submitted before 09:25"):
        _run(world, now=Clock(EVENING, EVENING, SESSION))
    [report] = world.report_store.saved
    assert (report.outcome, report.failed_stage) == (CycleOutcome.ERROR, "submission_window")
    assert report.error is not None
    assert report.error.startswith("SubmissionWindowError: Wed 2026-09-30 10:00 ET")
    assert report.plan is not None
    assert len(report.plan.orders) == 6
    assert report.decision is None
    assert world.gate.summaries == []
    assert world.broker.submitted == []


def test_the_window_is_checked_again_after_a_slow_approval() -> None:
    clock = Clock(EVENING)
    world = World(gate=_SlowGate(clock))
    with pytest.raises(SubmissionWindowError, match="opg"):
        _run(world, now=clock)
    [report] = world.report_store.saved
    assert (report.outcome, report.failed_stage) == (CycleOutcome.ERROR, "submission_window")
    assert report.decision is not None
    assert report.decision.status is ApprovalStatus.APPROVED
    assert len(world.gate.summaries) == 1
    assert world.broker.submitted == []
    assert (report.execution, report.execution_interrupted) == (None, False)


@pytest.mark.parametrize(
    ("now", "options", "outcome"),
    [
        pytest.param(SESSION, CycleOptions(any_time=True), CycleOutcome.SUBMITTED, id="any-time"),
        pytest.param(SESSION, DRY, CycleOutcome.DRY_RUN, id="dry-run"),
        pytest.param(WEEKEND, CycleOptions(), CycleOutcome.SUBMITTED, id="weekend"),
        pytest.param(EVENING, CycleOptions(), CycleOutcome.SUBMITTED, id="weekday-evening"),
    ],
)
def test_the_window_check_is_skipped_or_passes(
    now: datetime, options: CycleOptions, outcome: CycleOutcome
) -> None:
    world = World()
    # AS_OF is only live before TODAY's open: on the weekend clock the cycle is dated the weekend.
    as_of, today = (now.date(),) * 2 if now == WEEKEND else (AS_OF, TODAY)
    report = _run(world, options=options, as_of=as_of, today=today, now=Clock(now))
    assert report.outcome is outcome


def test_failed_legs_still_end_submitted_with_the_failures_reported() -> None:
    first = _held_ids()[0]
    world = World(broker=ScriptedBroker({first: SubmitStatus.REJECTED}, holdings=HELD))
    report = _run(world)
    assert report.outcome is CycleOutcome.SUBMITTED
    assert report.execution is not None
    assert report.execution.results[0].status is SubmitStatus.REJECTED
    assert report.execution.opening_halted is True
    assert world.broker.submitted == [first]


@pytest.mark.parametrize(
    ("raised", "outcome"),
    [
        pytest.param(RuntimeError("socket closed"), CycleOutcome.ERROR, id="exception"),
        pytest.param(KeyboardInterrupt(), CycleOutcome.INTERRUPTED, id="interrupt"),
    ],
)
def test_an_execution_that_raises_records_the_planned_ids(
    raised: BaseException, outcome: CycleOutcome
) -> None:
    ids = _held_ids()
    world = World(broker=ScriptedBroker({ids[0]: raised}, holdings=HELD))
    with pytest.raises(type(raised)):
        _run(world)
    [report] = world.report_store.saved
    assert (report.outcome, report.failed_stage) == (outcome, "execution")
    assert report.decision is not None
    assert report.decision.status is ApprovalStatus.APPROVED
    assert (report.execution, report.execution_interrupted) == (None, True)
    assert report.planned_client_order_ids == ids
    assert ids[0].startswith(f"hf-2026-09-30-{HELD_OUTSIDE}-sell-100")  # reducing leg first
    assert world.broker.submitted == [ids[0]]


def test_an_unpreparable_plan_records_no_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    def malformed(plan: OrderPlan) -> NoReturn:
        raise ValueError("duplicate client_order_id")

    monkeypatch.setattr(cycle, "prepare_submission", malformed)
    world = World(broker=ScriptedBroker({_held_ids()[0]: RuntimeError("down")}, holdings=HELD))
    with pytest.raises(RuntimeError, match="down"):
        _run(world)
    [report] = world.report_store.saved
    assert (report.execution_interrupted, report.planned_client_order_ids) == (True, ())


def _flip_book() -> TargetPortfolio:
    """Tech and Health each long one name and short another: every sector nets to zero."""
    positions = tuple(
        Position(
            ticker=ticker,
            sector=sector,
            side=Side.LONG if weight > 0 else Side.SHORT,
            weight=weight,
            alpha=0.0,
            beta=0.0,
        )
        for ticker, sector, weight in (
            ("T0", "Tech", 0.06),
            ("T1", "Tech", -0.06),
            ("H0", "Health", 0.05),
            ("H1", "Health", -0.05),
        )
    )
    return TargetPortfolio(
        as_of=AS_OF,
        positions=positions,
        excluded={},
        gross=0.22,
        net=0.0,
        beta=0.0,
        expected_vol=0.0,
    )


def _flip_world(monkeypatch: pytest.MonkeyPatch, holdings: tuple[Holding, ...]) -> World:
    monkeypatch.setattr(cycle, "build_portfolio", lambda *args, **kwargs: _flip_book())
    limits = dataclasses.replace(LOOSE_LIMITS, sector_net=0.04)
    params = _params(fit_to_limits=False, limits=limits)
    return World(params=params, broker=ScriptedBroker(holdings=holdings))


def test_a_book_with_no_flip_is_approved_on_the_target(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _flip_world(monkeypatch, ())
    report = _run(world)
    assert report.outcome is CycleOutcome.SUBMITTED
    assert report.verdict is not None
    assert report.verdict.approved


def test_two_flips_whose_deferral_leaves_a_sector_net_above_the_cap_are_vetoed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # T1 and H1 are held long and targeted short: their open legs are deferred, so the book
    # that results holds only T0 (+0.06 Tech) and H0 (+0.05 Health), over the 0.04 cap.
    world = _flip_world(monkeypatch, (Holding(ticker="H1", shares=100), Holding("T1", 100)))
    report = _run(world)
    assert report.outcome is CycleOutcome.BLOCKED
    assert report.verdict is not None
    assert not report.verdict.approved
    assert {"sector_net:Health", "sector_net:Tech"} <= {v.check for v in report.verdict.violations}
    assert report.plan is not None
    assert (report.plan.orders, report.plan.blocked) == ((), "veto")
    assert world.broker.submitted == []


def test_a_post_deferral_book_is_checked_against_the_exposure_caps_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the flips leave Tech +0.06, Health +0.05 and net +0.11: within these exposure caps. Only
    # the target goes through the factor model (name_risk, vol, ...), never the resulting book
    calls: list[TargetPortfolio] = []
    real = cycle.assess_portfolio

    def spy(target: TargetPortfolio, *args: Any, **kwargs: Any) -> Any:
        calls.append(target)
        return real(target, *args, **kwargs)

    monkeypatch.setattr(cycle, "assess_portfolio", spy)
    world = _flip_world(monkeypatch, (Holding(ticker="H1", shares=100), Holding("T1", 100)))
    limits = dataclasses.replace(LOOSE_LIMITS, sector_net=0.07, net=0.2)
    world.params = _params(fit_to_limits=False, limits=limits)
    assert _run(world).outcome is CycleOutcome.SUBMITTED
    assert len(calls) == 1


def test_a_vetoed_target_is_not_assessed_again(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[TargetPortfolio] = []
    real = cycle.assess_portfolio

    def spy(target: TargetPortfolio, *args: Any, **kwargs: Any) -> Any:
        calls.append(target)
        return real(target, *args, **kwargs)

    monkeypatch.setattr(cycle, "assess_portfolio", spy)
    world = _flip_world(monkeypatch, (Holding(ticker="T1", shares=100),))
    world.params = _params(
        fit_to_limits=False, limits=dataclasses.replace(LOOSE_LIMITS, gross=0.1)
    )  # the target itself breaks the gross limit
    assert _run(world).outcome is CycleOutcome.BLOCKED
    assert len(calls) == 1


def test_a_failing_gate_is_an_approval_error() -> None:
    world = World(gate=ScriptedApprovalGate([]))  # raises: out of answers
    with pytest.raises(AssertionError, match="out of answers"):
        _run(world)
    [report] = world.report_store.saved
    assert (report.outcome, report.failed_stage) == (CycleOutcome.ERROR, "approval")
    assert report.decision is None


# --- orders an earlier cycle left open at the broker ---------------------------------------

PRIOR_AS_OF = date(2026, 9, 29)  # Tuesday
PRIOR_AT = datetime(2026, 9, 29, 22, 0, tzinfo=UTC)  # Tue 18:00 EDT: its deadline is Wed 16:00 ET
MORNING = datetime(2026, 9, 30, 12, 0, tzinfo=UTC)  # Wed 08:00 EDT: before the open and deadline


def _status(client_order_id: str, state: OrderState) -> OrderStatus:
    return dataclasses.replace(not_found(client_order_id), state=state)


def _earlier_cycle(
    world: World, *, as_of: date = PRIOR_AS_OF, at: datetime = PRIOR_AT
) -> list[str]:
    """Submit a full cycle for ``as_of`` at ``at`` (the broker still holds nothing), give the
    world a fresh gate and return the submitted ids.
    """
    report = _run(world, as_of=as_of, today=AS_OF, now=Clock(at))
    assert report.outcome is CycleOutcome.SUBMITTED
    ids = list(world.broker.submitted)
    world.broker.submitted.clear()
    world.gate = ScriptedApprovalGate([True])
    return ids


def _open_at_broker(world: World, ids: list[str], state: OrderState = OrderState.PENDING) -> None:
    world.broker.orders = {cid: _status(cid, state) for cid in ids}


def _interrupted(world: World) -> None:
    """Turn the stored report into an interrupted execution: its planned ids, no results."""
    [report] = world.report_store.saved
    world.report_store.saved[:] = [
        dataclasses.replace(
            report,
            outcome=CycleOutcome.ERROR,
            execution=None,
            execution_interrupted=True,
            planned_client_order_ids=tuple(_ids(report.plan)),
        )
    ]


def _refused(world: World, *, now: datetime = MORNING) -> PendingOrdersError:
    with pytest.raises(PendingOrdersError) as raised:
        _run(world, now=Clock(now))
    assert world.gate.summaries == []
    assert world.broker.submitted == []
    report = world.report_store.saved[-1]
    assert (report.outcome, report.failed_stage) == (CycleOutcome.ERROR, "pending_orders")
    assert report.decision is None
    return raised.value


def test_orders_still_queued_from_the_evening_cycle_block_the_morning_one() -> None:
    world = World()
    ids = _earlier_cycle(world)  # Tuesday evening: six opg orders queued, positions still flat
    assert len(ids) == 6
    assert world.broker.holdings == ()
    _open_at_broker(world, ids)
    message = str(_refused(world))
    assert message.startswith("6 order(s) from an earlier cycle are still open at the broker: ")
    assert message.endswith("; settle or wait for the open before running another cycle")
    listed = sorted(ids)
    assert message.index(f"{listed[0]} (as_of {PRIOR_AS_OF})") < message.index(listed[-1])
    assert sorted(world.broker.looked_up) == listed


UNREADABLE = {"2026-09-29_220000.json": "JSONDecodeError: Expecting value"}


def test_an_unreadable_earlier_report_refuses_the_cycle_before_any_broker_call() -> None:
    world = World()
    world.report_store.unreadable.update(UNREADABLE)
    message = str(_refused(world))
    assert "2026-09-29_220000.json" in message
    assert "unreadable" in message
    assert world.broker.looked_up == []


def test_an_unreadable_earlier_report_refuses_the_flatten_too() -> None:
    world = _latched()
    world.report_store.unreadable.update(UNREADABLE)
    with pytest.raises(PendingOrdersError, match=re.escape("2026-09-29_220000.json")):
        _run(world)
    assert world.broker.submitted == []
    assert world.broker.looked_up == []


@pytest.mark.parametrize(
    "state",
    [
        OrderState.FILLED,
        OrderState.PARTIAL_TERMINAL,
        OrderState.CANCELED,
        OrderState.REJECTED,
        OrderState.EXPIRED,
        OrderState.NOT_FOUND,  # the leg was acknowledged: settle's concern, not an open order
    ],
)
def test_earlier_orders_that_are_final_do_not_block(state: OrderState) -> None:
    world = World()
    ids = _earlier_cycle(world)
    _open_at_broker(world, ids, state)
    assert _run(world, now=Clock(MORNING)).outcome is CycleOutcome.SUBMITTED
    assert sorted(world.broker.looked_up) == sorted(ids)


def test_an_order_still_pending_after_its_fill_deadline_blocks_the_next_cycle() -> None:
    world = World()
    ids = _earlier_cycle(world)  # its nominal deadline is Wed 16:00 ET: a holiday can outlast it
    _open_at_broker(world, ids)
    message = str(_refused(world, now=EVENING))  # Wed 18:00 EDT
    assert message.startswith("6 order(s) from an earlier cycle are still open")
    assert sorted(world.broker.looked_up) == sorted(ids)


def test_an_order_still_pending_after_its_fill_deadline_blocks_the_breaker_flatten() -> None:
    world = World()
    ids = _earlier_cycle(world)
    _open_at_broker(world, ids)
    world.snapshot_store = _latched_store()
    world.broker.holdings = LONG_SHORT
    assert _run(world, now=Clock(EVENING)).outcome is CycleOutcome.HALTED_COOLDOWN
    assert world.broker.submitted == []
    assert sorted(world.broker.looked_up) == sorted(ids)


def test_a_final_order_past_its_fill_deadline_is_looked_up_and_does_not_block() -> None:
    world = World()
    ids = _earlier_cycle(world)
    _open_at_broker(world, ids, OrderState.FILLED)
    assert _run(world, now=Clock(EVENING)).outcome is CycleOutcome.SUBMITTED
    assert sorted(world.broker.looked_up) == sorted(ids)


def test_an_order_with_a_recorded_fill_is_not_looked_up() -> None:
    world = World()
    ids = _earlier_cycle(world)
    _open_at_broker(world, ids)
    [report] = world.report_store.saved
    assert report.execution is not None
    world.fills = InMemoryFillStore(
        [
            Fill(
                client_order_id=result.request.client_order_id,
                broker_order_id=None,
                cycle_as_of=PRIOR_AS_OF,
                ticker=result.request.order.ticker,
                action=result.request.order.action,
                requested_shares=result.request.order.shares,
                filled_shares=0,
                avg_price=None,
                filled_at=None,
                status=FillStatus.NOT_SUBMITTED,
                recorded_at=EVENING,
            )
            for result in report.execution.results
        ]
    )
    assert _run(world, now=Clock(EVENING)).outcome is CycleOutcome.SUBMITTED
    assert world.broker.looked_up == []


def test_an_earlier_dry_run_is_not_looked_up() -> None:
    world = World()
    ids = _earlier_cycle(world)
    _open_at_broker(world, ids)
    [report] = world.report_store.saved
    world.report_store.saved[:] = [dataclasses.replace(report, dry_run=True)]
    assert _run(world, now=Clock(MORNING)).outcome is CycleOutcome.SUBMITTED
    assert world.broker.looked_up == []


@pytest.mark.parametrize("interrupted", [False, True])
def test_a_rerun_of_the_same_as_of_keeps_the_duplicate_path(interrupted: bool) -> None:
    world = World()
    ids = _earlier_cycle(world, as_of=AS_OF, at=EVENING)
    _open_at_broker(world, ids)  # pending at the broker, but they are the new plan's own ids
    if interrupted:
        _interrupted(world)
    report = _run(world, now=Clock(EVENING + timedelta(minutes=5)))
    assert report.outcome is CycleOutcome.SUBMITTED
    assert world.broker.submitted == ids
    assert world.broker.looked_up == []


def test_only_ids_outside_the_new_plan_are_looked_up_and_listed() -> None:
    world = World()
    other = _earlier_cycle(world)
    own = _earlier_cycle(world, as_of=AS_OF, at=MORNING)
    assert not set(own) & set(other)
    _open_at_broker(world, [*own, *other])
    world.broker.looked_up.clear()  # the second earlier cycle looked the first one up
    message = str(_refused(world, now=MORNING + timedelta(minutes=5)))
    assert message.startswith("6 order(s) from an earlier cycle are still open")
    assert sorted(world.broker.looked_up) == sorted(other)
    assert not any(cid in message for cid in own)


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(OrderState.UNRECOGNISED, id="unrecognised"),
        pytest.param(OrderDataError("garbled body"), id="malformed-answer"),
    ],
)
def test_an_answer_that_cannot_be_trusted_fails_closed(answer: OrderState | Exception) -> None:
    world = World()
    ids = _earlier_cycle(world)
    _open_at_broker(world, ids, OrderState.FILLED)
    first_id = sorted(ids)[0]
    world.broker.orders[first_id] = (
        answer if isinstance(answer, Exception) else _status(first_id, answer)
    )
    message = str(_refused(world))
    assert message.startswith("1 order(s) from an earlier cycle are still open")
    assert first_id in message


def test_an_unacknowledged_unknown_order_blocks_until_its_fill_deadline() -> None:
    world = World()
    _earlier_cycle(world)  # the broker answers NOT_FOUND for every id
    _interrupted(world)  # ... and the report never saw it acknowledged
    assert str(_refused(world)).startswith("6 order(s) from an earlier cycle are still open")
    assert _run(world, now=Clock(EVENING)).outcome is CycleOutcome.SUBMITTED  # Wed after 16:00 ET


def test_a_dry_run_ignores_open_orders() -> None:
    world = World()
    ids = _earlier_cycle(world)
    _open_at_broker(world, ids)
    assert _run(world, options=DRY, now=Clock(MORNING)).outcome is CycleOutcome.DRY_RUN
    assert world.broker.looked_up == []


@pytest.mark.parametrize(
    ("changes", "outcome"),
    [
        pytest.param(
            {"limits": DEFAULT_LIMITS}, CycleOutcome.BLOCKED, id="blocked-by-the-veto"
        ),  # the seeded book breaks name_risk
        pytest.param({"researcher": ScriptedResearcher()}, CycleOutcome.NOTHING_TO_DO, id="empty"),
    ],
)
def test_a_plan_that_would_submit_nothing_is_not_checked(
    changes: dict[str, Any], outcome: CycleOutcome
) -> None:
    world = World()
    ids = _earlier_cycle(world)
    _open_at_broker(world, ids)
    if "limits" in changes:
        world.params = _params(**changes)
    else:
        world.researcher = changes["researcher"]
    assert _run(world, now=Clock(MORNING)).outcome is outcome
    assert world.broker.looked_up == []


# --- the intent record written before the first order is sent -------------------------------


def _prior_held_ids() -> list[str]:
    """The ids of a cycle for PRIOR_AS_OF over a book holding HELD (from one dry run)."""
    dry = _run(
        World(broker=ScriptedBroker(holdings=HELD)),
        options=DRY,
        as_of=PRIOR_AS_OF,
        today=AS_OF,
        now=Clock(PRIOR_AT),
    )
    return _ids(dry.plan)


def _killed_after_the_first_post() -> tuple[World, list[str]]:
    """A prior cycle whose process dies after its first post: the report store then refuses
    every ``save``, so only the intent can have been written."""
    ids = _prior_held_ids()
    world = World(broker=ScriptedBroker({ids[1]: KeyboardInterrupt()}, holdings=HELD))
    world.report_store.fail = OSError("the process is dead")
    with pytest.raises(KeyboardInterrupt):
        _run(world, as_of=PRIOR_AS_OF, today=AS_OF, now=Clock(PRIOR_AT))
    assert world.report_store.saved == []
    assert world.broker.submitted == ids[:2]
    world.report_store.fail = None
    world.broker.submitted.clear()
    world.gate = ScriptedApprovalGate([True])
    return world, ids


def test_a_hard_kill_after_the_first_post_leaves_an_intent_the_next_cycle_refuses_on() -> None:
    world, ids = _killed_after_the_first_post()
    [intent] = world.report_store.intents
    assert intent.planned_client_order_ids == tuple(ids)
    assert (intent.outcome, intent.execution_interrupted) == (CycleOutcome.INTERRUPTED, True)
    _open_at_broker(world, ids[:1])
    message = str(_refused(world))
    assert message.startswith(f"{len(ids)} order(s) from an earlier cycle are still open")
    assert ids[0] in message
    assert sorted(world.broker.looked_up) == sorted(ids)


def test_settle_reconciles_an_intent_left_by_a_hard_kill_once_the_order_fills() -> None:
    world, ids = _killed_after_the_first_post()
    [intent] = world.report_store.intents
    assert intent.plan is not None
    first = intent.plan.orders[0]
    assert ids[0].startswith(f"hf-{PRIOR_AS_OF}-{first.ticker}-")
    world.broker.orders = {
        ids[0]: OrderStatus(
            client_order_id=ids[0],
            state=OrderState.FILLED,
            broker_order_id=f"b-{ids[0]}",
            ticker=first.ticker,
            side="sell",
            filled_shares=Decimal(first.shares),
            avg_price=first.ref_price,
            filled_at=datetime(2026, 9, 30, 13, 30, tzinfo=UTC),
            broker_state="filled",
        )
    }
    fills = InMemoryFillStore()
    deps = SettleDeps(
        broker=world.broker,
        prices=world.prices,
        cycle_reports=world.report_store,
        fills=fills,
        opening=StaticOpeningBalance(),
        report_store=InMemorySettlementStore(),
    )
    report = run_settle(deps, as_of=AS_OF, today=AS_OF, now=Clock(EVENING))
    by_id = {fill.client_order_id: fill.status for fill in fills.saved}
    assert by_id[ids[0]] is FillStatus.FILLED  # the posted order is reconciled
    assert set(by_id) == set(ids)  # every planned id was looked up and settled
    assert all(by_id[cid] is FillStatus.NOT_SUBMITTED for cid in ids[1:])
    assert {fill.client_order_id for fill in report.new_fills} == set(ids)
    assert report.unsettled == ()


def test_a_hard_kill_intent_blocks_the_breaker_flatten_too() -> None:
    world, ids = _killed_after_the_first_post()
    _open_at_broker(world, ids[:1])
    world.broker.holdings = LONG_SHORT
    flatten = _latched(report_store=world.report_store, broker=world.broker)
    assert _run(flatten, now=Clock(MORNING)).outcome is CycleOutcome.HALTED_COOLDOWN
    assert flatten.broker.submitted == []


def test_a_failing_intent_save_sends_nothing() -> None:
    world = World(broker=ScriptedBroker(holdings=HELD))
    world.report_store.intent_fail = OSError("disk full")
    with pytest.raises(OSError, match="disk full"):
        _run(world)
    assert world.broker.submitted == []
    [report] = world.report_store.saved
    assert (report.outcome, report.failed_stage) == (CycleOutcome.ERROR, "execution")
    assert world.report_store.intents == []


def test_the_final_report_replaces_the_intent() -> None:
    world = World(broker=ScriptedBroker(holdings=HELD))
    report = _run(world)
    assert report.outcome is CycleOutcome.SUBMITTED
    assert world.report_store.intents == []
    assert world.report_store.load_all().reports == (report,)


def test_the_error_report_replaces_the_intent() -> None:
    ids = _held_ids()
    world = World(broker=ScriptedBroker({ids[0]: RuntimeError("down")}, holdings=HELD))
    with pytest.raises(RuntimeError, match="down"):
        _run(world)
    assert world.report_store.intents == []
    assert len(world.report_store.saved) == 1


def test_a_failed_discard_leaves_a_stale_intent_the_final_report_hides() -> None:
    world = World(broker=ScriptedBroker(holdings=HELD))
    world.report_store.discard_fail = OSError("busy")
    report = _run(world)
    assert len(world.report_store.intents) == 1
    assert world.report_store.load_all().reports == (report,)


def test_a_final_report_that_cannot_be_saved_keeps_the_intent_for_the_next_cycle() -> None:
    world = World(broker=ScriptedBroker(holdings=HELD))
    world.report_store.fail = OSError("disk full")
    with pytest.raises(ReportSaveError):
        _run(world, as_of=PRIOR_AS_OF, today=AS_OF, now=Clock(PRIOR_AT))
    ids = world.broker.submitted[:]
    world.broker.submitted.clear()
    assert len(world.report_store.intents) == 1
    world.report_store.fail = None
    world.gate = ScriptedApprovalGate([True])
    _open_at_broker(world, ids)
    assert str(_refused(world)).startswith(f"{len(ids)} order(s) from an earlier cycle")


def test_an_intent_whose_ids_are_the_new_plans_own_keeps_the_duplicate_path() -> None:
    world = World(broker=ScriptedBroker(holdings=HELD))
    world.report_store.fail = OSError("disk full")
    with pytest.raises(ReportSaveError):
        _run(world)
    world.report_store.fail = None
    world.broker.submitted.clear()
    world.gate = ScriptedApprovalGate([True])
    assert _run(world, now=Clock(EVENING + timedelta(minutes=5))).outcome is CycleOutcome.SUBMITTED
    assert world.broker.submitted == list(_held_ids())


# --- submission predicates: what the raising checks test, without raising ------------------


def _bare_run() -> Any:
    return cycle._Run(as_of=AS_OF, started_at=EVENING, dry_run=False)


def test_the_window_predicate_returns_the_instant_inside_the_window() -> None:
    run = _bare_run()
    assert cycle._window_closed(run, CycleOptions(), Clock(SESSION)) == SESSION
    assert run.stage == "submission_window"
    assert cycle._window_closed(run, CycleOptions(), Clock(EVENING)) is None


def test_the_window_predicate_reads_no_clock_with_any_time() -> None:
    run, clock = _bare_run(), Clock(SESSION)
    assert cycle._window_closed(run, CycleOptions(any_time=True), clock) is None
    assert (clock.calls, run.stage) == (0, "inputs")


def test_the_pending_predicate_lists_open_earlier_orders_without_raising() -> None:
    world = World()
    ids = _earlier_cycle(world)
    _open_at_broker(world, ids)
    run = _bare_run()
    still_open = cycle._open_orders(
        world.deps, run, OrderPlan(AS_OF, (), {}, {}, None), Clock(MORNING)
    )
    assert sorted(order.request.client_order_id for order in still_open) == sorted(ids)
    assert run.stage == "pending_orders"


def test_the_pending_predicate_is_empty_without_earlier_reports() -> None:
    clock = Clock(MORNING)
    plan = OrderPlan(AS_OF, (), {}, {}, None)
    assert cycle._open_orders(World().deps, _bare_run(), plan, clock) == []
    assert clock.calls == 0
