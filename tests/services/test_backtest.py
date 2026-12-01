import dataclasses
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from typing import Any

import numpy as np
import pandas as pd
import pytest

from hedge_fund.adapters.approval.auto import AutoApprovalGate
from hedge_fund.adapters.broker.simulated import SimulatedBroker
from hedge_fund.adapters.data.frozen_providers import (
    FrozenDataProvider,
    FrozenFundamentalsProvider,
    FrozenMacroProvider,
)
from hedge_fund.adapters.research.neutral import NeutralResearcher
from hedge_fund.domain.account import AccountSnapshot
from hedge_fund.domain.backtest import (
    MEMBERSHIP_FLOOR,
    BacktestReport,
    FlaggedSpan,
    FrozenData,
    MemberSpan,
    SimCosts,
)
from hedge_fund.domain.cycle import CycleOptions, CycleOutcome, CycleReport
from hedge_fund.domain.macro import MACRO_SERIES
from hedge_fund.domain.orders import Order, OrderAction, OrderPlan
from hedge_fund.domain.risk import BreakerState, RiskVerdict
from hedge_fund.domain.shortlist import Candidate, Shortlist, Side
from hedge_fund.engine.backtest.clock import SimClock
from hedge_fund.engine.backtest.pit_prices import closes_as_of
from hedge_fund.engine.risk.breakers import BreakerParams
from hedge_fund.engine.risk.factor_model import empty_breakdown
from hedge_fund.ports.macro import MacroProvider, MacroProviderError
from hedge_fund.ports.research import Researcher
from hedge_fund.services.backtest import (
    ACCEPTED_OUTCOMES,
    BacktestDeps,
    BacktestError,
    backtest_run_id,
    run_backtest,
)
from hedge_fund.services.cycle import CycleDeps, CycleParams
from tests.factories import make_closes, make_frozen_data
from tests.fakes import (
    InMemoryReportStore,
    InMemoryResearchStore,
    InMemorySnapshotStore,
    ScriptedBroker,
)

START = date(2024, 1, 29)
END = date(2024, 2, 2)  # Jan 29, 30, 31, Feb 1, 2: one rebalance, Feb 1
FEB_1 = date(2024, 2, 1)
HALTED = CycleOutcome.HALTED_PREFLIGHT


def _planned(deps: CycleDeps, as_of: date) -> Shortlist:
    """The shortlist the tests plan: the tiny store has no fundamentals at its dates."""
    return Shortlist(as_of, (Candidate("AAA", "Energy", Side.LONG, 1, 1.0),), {})


@dataclass(frozen=True)
class FakePlanData:
    as_of: date


def _plan_data(deps: CycleDeps, as_of: date) -> FakePlanData:
    return FakePlanData(as_of)


def _select(deps: CycleDeps, data: FakePlanData) -> Shortlist:
    return _planned(deps, data.as_of)


@pytest.fixture(autouse=True)
def _plan(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("hedge_fund.services.backtest.plan_data", _plan_data)
    monkeypatch.setattr("hedge_fund.services.backtest.select_shortlist", _select)


class RecordingResearcher:
    """The ``researcher`` factory: records each shortlist and builds a NeutralResearcher."""

    def __init__(self) -> None:
        self.shortlists: list[Shortlist] = []
        self.made: list[Researcher] = []

    def __call__(self, shortlist: Shortlist) -> Researcher:
        self.shortlists.append(shortlist)
        self.made.append(NeutralResearcher(shortlist))
        return self.made[-1]


def _deps(data: FrozenData | None = None, **changes: Any) -> BacktestDeps:
    data = data or make_frozen_data()
    base = BacktestDeps(
        data=data,
        store_digest="a" * 64,
        cash=100_000.0,
        costs=SimCosts(),
        broker=SimulatedBroker(data, 100_000.0),
        snapshot_store=InMemorySnapshotStore(),
        report_store=InMemoryReportStore(),
        research_store=InMemoryResearchStore(),
        gate=AutoApprovalGate(),
        prices=lambda day: FrozenDataProvider(data, day),
        fundamentals=FrozenFundamentalsProvider(data),
        macro=lambda day: FrozenMacroProvider(data, day),
        researcher=NeutralResearcher,
    )
    return replace(base, **changes)


def _cycle_report(
    as_of: date, started_at: datetime, outcome: CycleOutcome, shortlist: Shortlist | None
) -> CycleReport:
    return CycleReport(
        as_of=as_of,
        started_at=started_at,
        dry_run=False,
        outcome=outcome,
        failed_stage=None,
        error=None,
        account=None,
        price_unresolved={},
        fundamentals_unresolved={},
        shortlist=shortlist,
        research=None,
        research_reused=False,
        target=None,
        verdict=None,
        order_prices=None,
        plan=None,
        decision=None,
        execution=None,
        execution_interrupted=False,
        planned_client_order_ids=(),
    )


@dataclass
class Call:
    deps: CycleDeps
    as_of: date
    today: date
    options: CycleOptions
    started: datetime
    snapshots_before: int
    data: object = None


@dataclass
class StubCycle:
    """A ``cycle`` that records its calls and reports ``outcome`` with the planned shortlist."""

    store: InMemorySnapshotStore
    outcome: CycleOutcome = CycleOutcome.SUBMITTED
    raises: Exception | None = None
    calls: list[Call] = field(default_factory=list)

    def __call__(
        self,
        deps: CycleDeps,
        *,
        as_of: date,
        today: date,
        options: CycleOptions,
        now: Callable[[], datetime],
        data: object,
    ) -> CycleReport:
        started = now()
        self.calls.append(Call(deps, as_of, today, options, started, len(self.store.saved), data))
        if self.raises is not None:
            raise self.raises
        return _cycle_report(as_of, started, self.outcome, _planned(deps, as_of))


def _run(
    deps: BacktestDeps | None = None, start: date = START, end: date = END, **stub: Any
) -> tuple[BacktestReport, StubCycle, BacktestDeps]:
    deps = deps or _deps()
    assert isinstance(deps.snapshot_store, InMemorySnapshotStore)
    cycle = StubCycle(deps.snapshot_store, **stub)
    report = run_backtest(deps, start=start, end=end, cycle=cycle)
    return report, cycle, deps


def _snapshot() -> AccountSnapshot:
    return AccountSnapshot(
        as_of=START, observed_at=datetime(2024, 1, 29, tzinfo=UTC), equity=1.0, holdings=()
    )


def _held_runs() -> InMemoryReportStore:
    store = InMemoryReportStore()
    store.unreadable = {"2024-01-01_000000.json": "ValueError: bad"}
    return store


def _guard_cases() -> list[tuple[str, dict[str, Any], date, date, str]]:
    return [
        ("broker", {"broker": ScriptedBroker()}, START, END, "only runs against SimulatedBroker"),
        (
            "snapshots",
            {"snapshot_store": InMemorySnapshotStore([_snapshot()])},
            START,
            END,
            "--root already holds snapshots or runs",
        ),
        (
            "unreadable runs",
            {"report_store": _held_runs()},
            START,
            END,
            "--root already holds unreadable run files",
        ),
        (
            "runs",
            {
                "report_store": InMemoryReportStore(
                    [
                        _cycle_report(
                            START, datetime(2024, 1, 29, tzinfo=UTC), CycleOutcome.ERROR, None
                        )
                    ]
                )
            },
            START,
            END,
            "--root already holds snapshots or runs",
        ),
        ("floor", {}, date(2007, 12, 31), END, str(MEMBERSHIP_FLOOR)),
        ("before the store", {}, date(2023, 12, 29), END, "window outside the store's coverage"),
        ("after the store", {}, START, date(2024, 2, 12), "window outside the store's coverage"),
        (
            "reversed",
            {},
            date(2024, 2, 1),
            date(2024, 1, 31),
            "window outside the store's coverage",
        ),
        ("one day", {}, START, START, "at least three trading days"),
        ("two days", {}, START, date(2024, 1, 30), "at least three trading days"),
        ("weekend", {}, date(2024, 1, 5), date(2024, 1, 7), "at least three trading days"),
    ]


@pytest.mark.parametrize(
    ("name", "changes", "start", "end", "message"),
    _guard_cases(),
    ids=[case[0] for case in _guard_cases()],
)
def test_guard_refuses_before_any_cycle(
    name: str, changes: dict[str, Any], start: date, end: date, message: str
) -> None:
    deps = _deps(**changes)
    cycle = StubCycle(InMemorySnapshotStore())
    with pytest.raises(BacktestError, match=re.escape(message)):
        run_backtest(deps, start=start, end=end, cycle=cycle)
    assert cycle.calls == []


def test_guards_run_in_order() -> None:
    deps = _deps(broker=ScriptedBroker(), snapshot_store=InMemorySnapshotStore([_snapshot()]))
    with pytest.raises(BacktestError, match="SimulatedBroker"):
        run_backtest(
            deps,
            start=date(2007, 1, 1),
            end=date(2007, 1, 1),
            cycle=StubCycle(InMemorySnapshotStore()),
        )


def test_run_id_format_and_determinism() -> None:
    first = backtest_run_id(_deps(), START, END)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{4}-\d{2}-\d{2}_[0-9a-f]{12}", first)
    assert first.startswith("2024-01-29_2024-02-02_")
    assert backtest_run_id(_deps(), START, END) == first


@pytest.mark.parametrize(
    "changes",
    [
        {"cash": 50_000.0},
        {"costs": SimCosts(slippage_bps=10.0)},
        {"costs": SimCosts(borrow_rate=0.01)},
        {"store_digest": "b" * 64},
        {"max_halt_streak": 2},
    ],
)
def test_run_id_is_sensitive_to_its_inputs(changes: dict[str, Any]) -> None:
    assert backtest_run_id(_deps(**changes), START, END) != backtest_run_id(_deps(), START, END)


def test_run_id_is_sensitive_to_the_window() -> None:
    base = backtest_run_id(_deps(), START, END)
    assert backtest_run_id(_deps(), START, date(2024, 2, 5)) != base
    assert backtest_run_id(_deps(), date(2024, 1, 30), END) != base


def test_run_id_is_sensitive_to_params() -> None:
    deps = _deps()
    other = replace(deps.params, breakers=replace(deps.params.breakers, daily_loss=0.5))
    assert backtest_run_id(replace(deps, params=other), START, END) != backtest_run_id(
        deps, START, END
    )


def test_one_snapshot_per_window_day() -> None:
    _, _, deps = _run()
    assert isinstance(deps.snapshot_store, InMemorySnapshotStore)
    assert [snap.as_of for snap in deps.snapshot_store.saved] == [
        date(2024, 1, 29),
        date(2024, 1, 30),
        date(2024, 1, 31),
        date(2024, 2, 1),
        date(2024, 2, 2),
    ]


def test_cycle_runs_on_rebalance_days_only() -> None:
    _, cycle, _ = _run(start=date(2024, 1, 1), end=date(2024, 2, 9))
    assert [call.as_of for call in cycle.calls] == [date(2024, 1, 1), FEB_1]


def test_mid_month_start_waits_for_the_next_months_first_day() -> None:
    _, cycle, _ = _run(start=date(2024, 1, 10), end=date(2024, 2, 5))
    assert [call.as_of for call in cycle.calls] == [FEB_1]


def test_cycle_arguments() -> None:
    researcher = RecordingResearcher()
    _, cycle, deps = _run(_deps(researcher=researcher))
    (call,) = cycle.calls
    assert call.as_of == call.today == FEB_1
    assert call.options == CycleOptions(any_time=True, fresh_research=True, budget=None)
    assert call.deps.universe.list_date == FEB_1
    assert call.deps.params is deps.params
    assert call.deps.broker is deps.broker
    assert call.deps.gate is deps.gate
    assert call.deps.report_store is deps.report_store
    assert call.deps.snapshot_store is deps.snapshot_store
    assert call.deps.research_store is deps.research_store
    assert call.deps.fundamentals is deps.fundamentals
    assert isinstance(call.deps.prices, FrozenDataProvider)
    assert call.deps.prices.as_of == FEB_1
    assert call.deps.researcher is researcher.made[-1]
    assert researcher.shortlists[-1] == _planned(call.deps, FEB_1)
    assert call.data == FakePlanData(FEB_1)


def test_each_rebalance_reads_the_macro_series_as_of_its_day() -> None:
    data = make_frozen_data()
    days: list[date] = []

    def macro(day: date) -> MacroProvider:
        days.append(day)
        return FrozenMacroProvider(data, day)

    _, cycle, _ = _run(_deps(data, macro=macro))
    (call,) = cycle.calls
    assert days == [FEB_1]
    assert isinstance(call.deps.macro, FrozenMacroProvider)
    with pytest.raises(MacroProviderError, match="after as_of 2024-02-01"):
        call.deps.macro.series(MACRO_SERIES, START, date(2024, 2, 2))


def test_planning_failure_aborts_with_the_cause(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(deps: CycleDeps, as_of: date) -> FakePlanData:
        raise ValueError("no fundamentals")

    monkeypatch.setattr("hedge_fund.services.backtest.plan_data", fail)
    cycle = StubCycle(InMemorySnapshotStore())
    with pytest.raises(
        BacktestError, match=f"shortlist planning failed on {FEB_1}: no fund"
    ) as raised:
        run_backtest(_deps(), start=START, end=END, cycle=cycle)
    assert isinstance(raised.value.__cause__, ValueError)
    assert cycle.calls == []


def test_snapshot_is_taken_before_the_cycle() -> None:
    _, cycle, _ = _run()
    assert cycle.calls[0].snapshots_before == 4  # Jan 29, 30, 31 and Feb 1


def test_cycle_clock_is_after_the_days_snapshot() -> None:
    _, cycle, deps = _run()
    assert isinstance(deps.snapshot_store, InMemorySnapshotStore)
    observed = {snap.as_of: snap.observed_at for snap in deps.snapshot_store.saved}
    assert cycle.calls[0].started > observed[FEB_1]
    assert cycle.calls[0].started.date() == FEB_1


def test_custom_clock_is_used() -> None:
    clock = SimClock()
    clock.start_day(date(2024, 3, 1))
    clock()
    deps = _deps()
    with pytest.raises(ValueError, match="failed to move forward"):
        run_backtest(
            deps, start=START, end=END, cycle=StubCycle(InMemorySnapshotStore()), clock=clock
        )


@pytest.mark.parametrize("outcome", sorted(ACCEPTED_OUTCOMES))
def test_accepted_outcomes_do_not_abort(outcome: CycleOutcome) -> None:
    report, _, _ = _run(outcome=outcome)
    assert report.rebalances == 1


@pytest.mark.parametrize(
    "outcome",
    [
        CycleOutcome.ERROR,
        CycleOutcome.INTERRUPTED,
        CycleOutcome.REJECTED,
        CycleOutcome.DRY_RUN,
    ],
)
def test_other_outcomes_abort(outcome: CycleOutcome) -> None:
    with pytest.raises(BacktestError, match=f"{outcome.value}.*{FEB_1}|{FEB_1}.*{outcome.value}"):
        _run(outcome=outcome)


def test_a_cycle_exception_aborts_with_the_cause() -> None:
    boom = RuntimeError("boom")
    with pytest.raises(BacktestError, match=f"run_cycle failed on {FEB_1}: boom") as raised:
        _run(raises=boom)
    assert raised.value.__cause__ is boom


def test_a_cycle_that_built_another_shortlist_aborts() -> None:
    other = Shortlist(FEB_1, (Candidate("BBB", "Energy", Side.LONG, 1, 1.0),), {})

    def cycle(
        deps: CycleDeps,
        *,
        as_of: date,
        today: date,
        options: CycleOptions,
        now: Callable[[], datetime],
        data: object,
    ) -> CycleReport:
        return _cycle_report(as_of, now(), CycleOutcome.SUBMITTED, other)

    with pytest.raises(BacktestError, match=f"shortlist mismatch on {FEB_1}"):
        run_backtest(_deps(), start=START, end=END, cycle=cycle)


def test_a_cycle_report_without_a_shortlist_is_accepted() -> None:
    def cycle(
        deps: CycleDeps,
        *,
        as_of: date,
        today: date,
        options: CycleOptions,
        now: Callable[[], datetime],
        data: object,
    ) -> CycleReport:
        return _cycle_report(as_of, now(), CycleOutcome.SUBMITTED, None)

    assert run_backtest(_deps(), start=START, end=END, cycle=cycle).rebalances == 1


def _half_year_deps(**changes: Any) -> BacktestDeps:
    """A store of 130 business days from 2024-01-01: six rebalance days, Jan..Jun."""
    days = pd.bdate_range("2024-01-01", periods=130)
    closes = make_closes(["AAA", "BBB", "SPY"], n_days=130).set_axis(days, axis=0)
    data = make_frozen_data(closes=closes, opens=closes * 0.99, end=days[-1].date())
    return _deps(data, **changes)


def test_a_run_of_halted_rebalances_past_the_limit_is_flagged() -> None:
    deps = _half_year_deps(max_halt_streak=2)
    report, cycle, _ = _run(deps, start=date(2024, 1, 1), end=deps.data.end, outcome=HALTED)
    assert len(cycle.calls) == report.rebalances > 2
    assert report.metrics.honesty.max_halt_streak >= 3
    assert report.metrics.honesty.halt_streak_exceeded is True


def test_a_healthy_run_is_not_flagged_for_halts() -> None:
    deps = _half_year_deps(max_halt_streak=2)
    report, _, _ = _run(deps, start=date(2024, 1, 1), end=deps.data.end)
    assert report.metrics.honesty.max_halt_streak == 0
    assert report.metrics.honesty.halt_streak_exceeded is False


def test_the_halt_streak_limit_defaults_to_six() -> None:
    assert _deps().max_halt_streak == 6


def test_report_fields() -> None:
    deps = _deps(store_digest="c" * 64, cash=100_000.0, costs=SimCosts(slippage_bps=7.0))
    report, _, _ = _run(deps)
    assert report.run_id == backtest_run_id(deps, START, END)
    assert report.store_digest == "c" * 64
    assert (report.start, report.end) == (START, END)
    assert report.cash == 100_000.0
    assert report.costs == SimCosts(slippage_bps=7.0)
    assert report.trading_days == 5
    assert report.rebalances == 1
    assert report.metrics.strategy.start == START
    assert report.metrics.strategy.end == END


def test_benchmark_is_spy_over_the_window() -> None:
    data = make_frozen_data()
    report, _, _ = _run(_deps(data))
    spy = closes_as_of(data.closes["SPY"], "SPY", data.splits, data.dividends, as_of=END)
    window = spy.loc[pd.Timestamp(START) : pd.Timestamp(END)]
    assert report.metrics.benchmark.total_return == pytest.approx(
        window.iloc[-1] / window.iloc[0] - 1
    )
    assert (report.metrics.benchmark.start, report.metrics.benchmark.end) == (START, END)


def test_flagged_spans_are_counted_when_they_exclude_members() -> None:
    flagged = (FlaggedSpan(MemberSpan("AAA", date(2024, 1, 1), None), "another company"),)
    report, _, _ = _run(_deps(make_frozen_data(flagged=flagged)))
    assert report.metrics.honesty.flagged_excluded == 1


def test_a_missing_spy_close_aborts() -> None:
    data = make_frozen_data()
    closes = data.closes.copy()
    closes.loc[pd.Timestamp("2024-01-31"), "SPY"] = np.nan
    with pytest.raises(BacktestError, match=r"SPY.*2024-01-31"):
        _run(_deps(dataclasses.replace(data, closes=closes)))


def test_a_store_without_spy_aborts() -> None:
    data = make_frozen_data()
    stripped = dataclasses.replace(
        data, closes=data.closes.drop(columns="SPY"), opens=data.opens.drop(columns="SPY")
    )
    with pytest.raises(BacktestError, match="SPY"):
        _run(_deps(stripped))


def test_flatten_and_cooldown_cycles_are_accepted_outcomes() -> None:
    expected = {
        CycleOutcome.SUBMITTED,
        CycleOutcome.NOTHING_TO_DO,
        CycleOutcome.BLOCKED,
        CycleOutcome.HALTED_PREFLIGHT,
        CycleOutcome.FLATTENED_BREAKER,
        CycleOutcome.HALTED_COOLDOWN,
    }
    assert expected == ACCEPTED_OUTCOMES


CRASH = date(2024, 1, 16)  # a Tuesday
REBALANCES = [
    date(2024, 1, 1),
    FEB_1,
    date(2024, 3, 1),
    date(2024, 4, 1),
    date(2024, 5, 1),
    date(2024, 6, 3),
]


def _crash_deps(**changes: Any) -> BacktestDeps:
    """130 business days from 2024-01-01, no split or dividend: AAA trades at 100, then at 80
    from CRASH on; BBB holds at 50; SPY is a random walk."""
    days = pd.bdate_range("2024-01-01", periods=130)
    closes = pd.DataFrame(
        {
            "AAA": np.where(days >= pd.Timestamp(CRASH), 80.0, 100.0),
            "BBB": 50.0,
            "SPY": make_closes(["SPY"], n_days=130)["SPY"].to_numpy(),
        },
        index=days,
    )
    data = make_frozen_data(
        closes=closes, opens=closes.copy(), end=days[-1].date(), splits=(), dividends=()
    )
    return _deps(data, **changes)


def _buy_aaa_once(monkeypatch: pytest.MonkeyPatch) -> list[date]:
    """Replace the cycle's planning: the first call buys 900 AAA (about 90% of the cash), later
    calls plan nothing (NOTHING_TO_DO). Returns the dates planning ran on."""
    planned: list[date] = []

    def plan(
        deps: CycleDeps, run: Any, current: AccountSnapshot, nav: Any, latch: Any, **_: Any
    ) -> tuple[RiskVerdict, OrderPlan]:
        planned.append(run.as_of)
        orders = (Order("AAA", OrderAction.BUY, 900, 100.0, 90_000.0),) if len(planned) == 1 else ()
        quiet = BreakerState(0.0, 0.0, daily_tripped=False, drawdown_tripped=False)
        run.verdict = RiskVerdict(run.as_of, True, False, (), empty_breakdown(), quiet)
        run.plan = OrderPlan(run.as_of, orders, {}, {}, None)
        return run.verdict, run.plan

    monkeypatch.setattr("hedge_fund.services.cycle._plan", plan)
    return planned


def test_a_crash_is_flattened_cooled_down_and_rearmed(monkeypatch: pytest.MonkeyPatch) -> None:
    planned = _buy_aaa_once(monkeypatch)
    deps = _crash_deps()
    report = run_backtest(deps, start=date(2024, 1, 1), end=deps.data.end)
    assert isinstance(deps.report_store, InMemoryReportStore)
    cycles = deps.report_store.load_all().reports
    assert [c.as_of for c in cycles] == REBALANCES
    assert [c.outcome for c in cycles] == [
        CycleOutcome.SUBMITTED,
        CycleOutcome.FLATTENED_BREAKER,  # tripped on CRASH, still holding on Feb 1
        *[CycleOutcome.NOTHING_TO_DO] * 4,  # flat Feb 2, re-armed Mar 1 (Feb 2 + 28 days)
    ]
    assert planned == [REBALANCES[0], *REBALANCES[2:]]  # no planning on the flatten day
    flatten = cycles[1].plan
    assert flatten is not None
    assert [(o.ticker, o.action, o.shares) for o in flatten.orders] == [
        ("AAA", OrderAction.SELL, 900)
    ]
    assert deps.broker.positions() == ()
    assert isinstance(deps.snapshot_store, InMemorySnapshotStore)
    assert min(s.equity for s in deps.snapshot_store.saved) > 0
    honesty = report.metrics.honesty
    assert (honesty.flatten_count, honesty.cooldown_cycles) == (1, 0)
    # LATCHED from Tue Jan 16 to Thu Feb 29: 12 January and 21 February business days.
    assert (honesty.daily_breaker_days, honesty.drawdown_breaker_days) == (1, 33)
    assert (honesty.max_halt_streak, honesty.halt_streak_exceeded) == (1, False)  # the flatten


def test_a_crash_past_the_total_drawdown_cap_is_flattened_and_never_rearmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    planned = _buy_aaa_once(monkeypatch)
    params = replace(CycleParams(), breakers=BreakerParams(max_total_drawdown=0.10))
    deps = _crash_deps(params=params)  # the crash costs about 16%: terminal
    report = run_backtest(deps, start=date(2024, 1, 1), end=deps.data.end)
    assert isinstance(deps.report_store, InMemoryReportStore)
    assert [c.outcome for c in deps.report_store.load_all().reports] == [
        CycleOutcome.SUBMITTED,
        CycleOutcome.FLATTENED_BREAKER,
        *[CycleOutcome.HALTED_COOLDOWN] * 4,  # no re-arm on Mar 1 or later
    ]
    assert planned == [REBALANCES[0]]
    assert deps.broker.positions() == ()
    honesty = report.metrics.honesty
    assert (honesty.flatten_count, honesty.cooldown_cycles) == (1, 4)


def test_a_cooldown_longer_than_a_month_holds_one_rebalance_then_rearms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    planned = _buy_aaa_once(monkeypatch)
    params = replace(CycleParams(), breakers=BreakerParams(rearm_after_days=40))
    deps = _crash_deps(params=params)  # flat Feb 2, re-armed Mar 13
    report = run_backtest(deps, start=date(2024, 1, 1), end=deps.data.end)
    assert isinstance(deps.report_store, InMemoryReportStore)
    assert [c.outcome for c in deps.report_store.load_all().reports] == [
        CycleOutcome.SUBMITTED,
        CycleOutcome.FLATTENED_BREAKER,
        CycleOutcome.HALTED_COOLDOWN,
        *[CycleOutcome.NOTHING_TO_DO] * 3,
    ]
    assert planned == [REBALANCES[0], *REBALANCES[3:]]
    honesty = report.metrics.honesty
    assert (honesty.flatten_count, honesty.cooldown_cycles) == (1, 1)
    # The flatten and the cooldown cycle form one halt streak.
    assert (honesty.max_halt_streak, honesty.halt_streak_exceeded) == (2, False)
