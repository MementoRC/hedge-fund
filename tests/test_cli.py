"""The run-once CLI: flag wiring, the summary, exit codes and the adapter builder."""

from __future__ import annotations

import dataclasses
import json
import tomllib
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import click
import pytest
from typer.testing import CliRunner, Result

from hedge_fund import cli
from hedge_fund.adapters.account import JsonBreakerResetStore, JsonSnapshotStore
from hedge_fund.adapters.account.file_lock import FileCycleLock
from hedge_fund.adapters.account.json_adoption import JsonAdoptionStore
from hedge_fund.adapters.approval import ConsoleApprovalGate
from hedge_fund.adapters.broker import AlpacaPaperBroker
from hedge_fund.adapters.cost import load_prices
from hedge_fund.adapters.cycle import JsonCycleReportStore
from hedge_fund.adapters.data.fred_provider import FredProvider
from hedge_fund.adapters.research.store import JsonResearchStore
from hedge_fund.adapters.research.tradingagents import TradingAgentsResearcher
from hedge_fund.domain.account import AccountSnapshot
from hedge_fund.domain.cost import BudgetPlan, Estimate, EstimateSource, PriceTable, Spend
from hedge_fund.domain.cycle import HALT_OUTCOMES, CycleOptions, CycleOutcome, CycleReport
from hedge_fund.domain.execution import ExecutionReport, OrderRequest, SubmitResult, SubmitStatus
from hedge_fund.domain.orders import Order, OrderAction
from hedge_fund.domain.research import NameResearch, ResearchResult, RunRecord, Verdict
from hedge_fund.domain.risk import BreakerState, RiskBreakdown, RiskVerdict, Violation
from hedge_fund.domain.shortlist import Candidate, Side
from hedge_fund.ports.lock import CycleLockedError
from hedge_fund.ports.macro import MacroProviderError
from hedge_fund.services.cycle import (
    AdoptionRequiredError,
    CycleDeps,
    PendingOrdersError,
    ReportSaveError,
)
from tests.cycle_world import AS_OF, EVENING, MACRO, SESSION, Clock, World
from tests.fakes import FakeMacroProvider, InMemorySnapshotStore

REPO = Path(__file__).resolve().parents[1]
NIGHT = datetime(2026, 10, 1, 2, 0, tzinfo=UTC)  # 2026-09-30 22:00 in New York
runner = CliRunner()

BASE = CycleReport(
    as_of=AS_OF,
    started_at=EVENING,
    dry_run=False,
    outcome=CycleOutcome.HALTED_PREFLIGHT,
    failed_stage=None,
    error=None,
    account=None,
    price_unresolved={},
    fundamentals_unresolved={},
    shortlist=None,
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


def _use(monkeypatch: pytest.MonkeyPatch, world: World, now: datetime = NIGHT) -> list[Path]:
    """Swap the adapter builder for ``world`` (reports as JSON under --root, the price table
    from --prices) and the clock."""
    roots: list[Path] = []

    def build(root: Path, prices: Path) -> CycleDeps:
        roots.append(root)
        return dataclasses.replace(
            world.deps, report_store=JsonCycleReportStore(root), price_table=load_prices(prices)
        )

    monkeypatch.setattr(cli, "build_deps", build)
    monkeypatch.setattr(cli, "clock", Clock(now))
    return roots


def _invoke(*args: str) -> Result:
    return runner.invoke(cli.app, ["cycle", *args])


def _leg(status: SubmitStatus, reason: str | None = None) -> SubmitResult:
    order = Order(ticker="AAA", action=OrderAction.BUY, shares=1, ref_price=1.0, notional=1.0)
    request = OrderRequest(order=order, client_order_id="hf-2026-09-30-AAA-buy-1")
    return SubmitResult(request=request, status=status, broker_order_id=None, reason=reason)


def _submitted(*statuses: SubmitStatus) -> CycleReport:
    execution = ExecutionReport(
        as_of=AS_OF,
        blocked=None,
        results=tuple(_leg(status) for status in statuses),
        opening_halted=False,
    )
    return dataclasses.replace(BASE, outcome=CycleOutcome.SUBMITTED, execution=execution)


def _canned(monkeypatch: pytest.MonkeyPatch, outcome: CycleReport | BaseException) -> list[Any]:
    """Replace run_cycle: record its arguments, then return ``outcome`` or raise it."""
    calls: list[Any] = []

    def run_cycle(deps: CycleDeps, **kwargs: Any) -> CycleReport:
        calls.append((deps, kwargs))
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(cli, "run_cycle", run_cycle)
    monkeypatch.setattr(cli, "build_deps", lambda root, prices: (root, prices))
    monkeypatch.setattr(cli, "clock", Clock(NIGHT))
    return calls


# --- the command -------------------------------------------------------------------------


def test_cycle_is_a_named_subcommand() -> None:
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    assert "cycle" in result.output
    # CI (GITHUB_ACTIONS, FORCE_COLOR) makes Rich style the help; compare the plain text.
    help_text = click.unstyle(runner.invoke(cli.app, ["cycle", "--help"]).output)
    for flag in (
        "--as-of",
        "--dry-run",
        "--fresh-research",
        "--any-time",
        "--k",
        "--budget",
        "--prices",
        "--root",
    ):
        assert flag in help_text


def test_flags_reach_run_cycle(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _canned(monkeypatch, BASE)
    args = ["--as-of", "2026-09-29", "--dry-run", "--fresh-research", "--any-time", "-k", "2"]
    budget = ["--budget", "12.5", "--prices", str(tmp_path / "p.toml")]
    result = _invoke(*args, *budget, "--root", str(tmp_path))
    assert result.exit_code == 0, result.output
    [(deps, kwargs)] = calls
    assert deps == (tmp_path, tmp_path / "p.toml")
    assert kwargs["as_of"] == date(2026, 9, 29)
    assert kwargs["today"] == AS_OF  # 02:00 UTC on 10-01 is still 09-30 in New York
    assert kwargs["options"] == CycleOptions(
        dry_run=True, fresh_research=True, k=2, any_time=True, budget=12.5
    )
    assert kwargs["now"] is cli.clock


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _canned(monkeypatch, BASE)
    assert _invoke().exit_code == 0
    [(deps, kwargs)] = calls
    assert deps == (Path("data"), Path("data") / "prices.toml")
    assert (kwargs["as_of"], kwargs["today"]) == (AS_OF, AS_OF)
    assert kwargs["options"] == CycleOptions()


def test_adopt_account_is_a_flag_that_reaches_the_options_and_is_off_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    help_text = click.unstyle(runner.invoke(cli.app, ["cycle", "--help"]).output)
    assert "--adopt-account" in help_text
    calls = _canned(monkeypatch, BASE)
    assert _invoke("--adopt-account").exit_code == 0
    assert _invoke().exit_code == 0
    [(_, adopting), (_, plain)] = calls
    assert adopting["options"] == CycleOptions(adopt_account=True)
    assert plain["options"].adopt_account is False


def test_a_root_that_must_be_adopted_exits_1_with_the_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    message = "account a1 holds 2 position(s); rerun with --adopt-account to take it over"
    _canned(monkeypatch, AdoptionRequiredError(message))
    result = _invoke("--root", str(tmp_path))
    assert result.exit_code == 1
    assert message in result.stderr
    assert "partial report" not in result.stderr


def test_k_must_be_at_least_one(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _canned(monkeypatch, BASE)
    assert _invoke("-k", "0").exit_code == 2
    assert calls == []


# --- exit codes and output ---------------------------------------------------------------


def test_a_dry_run_exits_0_and_writes_a_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    world = World()
    roots = _use(monkeypatch, world)
    result = _invoke("--dry-run", "--root", str(tmp_path))
    assert result.exit_code == 0, result.output
    assert roots == [tmp_path]
    lines = result.stdout.splitlines()
    assert lines[:2] == ["outcome: dry-run", "as_of: 2026-09-30"]
    assert "account: equity 1,000,000.00, 0 holdings" in lines
    assert "shortlist: 6 candidates" in lines
    assert "research: 6 names, 18 runs, error runs: 0" in lines
    assert "spend: $0.00 over 18 runs, unknown cost: 18, over budget: n/a" in lines
    assert not any(line.startswith("budget:") for line in lines)
    assert "verdict: approved" in lines
    assert "orders: 6" in lines
    assert lines[-1] == f"reports: {tmp_path / 'runs'}"
    [path] = (tmp_path / "runs").iterdir()
    assert path.name == "2026-09-30_020000.json"
    assert json.loads(path.read_text(encoding="utf-8"))["outcome"] == "dry-run"
    assert world.snapshot_store.saved == []


def test_a_submitted_cycle_exits_0_and_lists_every_leg(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    world = World()
    _use(monkeypatch, world)
    result = _invoke("--root", str(tmp_path))
    assert result.exit_code == 0, result.output
    assert result.stdout.startswith("outcome: submitted\n")
    for client_id in world.broker.submitted:
        assert f"  {client_id}: accepted" in result.stdout
    assert len(world.broker.submitted) == 6


@pytest.mark.parametrize(
    ("statuses", "code"),
    [
        pytest.param((SubmitStatus.ACCEPTED, SubmitStatus.DUPLICATE), 0, id="accepted-duplicate"),
        pytest.param((SubmitStatus.ACCEPTED, SubmitStatus.DEFERRED), 0, id="deferred"),
        pytest.param((SubmitStatus.REJECTED, SubmitStatus.SKIPPED), 2, id="rejected"),
        pytest.param((SubmitStatus.ACCEPTED, SubmitStatus.ERROR), 2, id="error"),
    ],
)
def test_failed_legs_exit_2(
    monkeypatch: pytest.MonkeyPatch, statuses: tuple[SubmitStatus, ...], code: int
) -> None:
    _canned(monkeypatch, _submitted(*statuses))
    result = _invoke()
    assert result.exit_code == code
    assert f"  hf-2026-09-30-AAA-buy-1: {statuses[-1].value}" in result.stdout


def test_inside_the_window_exits_1_with_the_opg_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use(monkeypatch, World(), now=SESSION)
    result = _invoke("--root", str(tmp_path))
    assert result.exit_code == 1
    assert "opg orders must be submitted before 09:25 ET or after the close" in result.stderr
    assert "--any-time overrides this check" in result.stderr
    [path] = (tmp_path / "runs").iterdir()
    assert json.loads(path.read_text(encoding="utf-8"))["failed_stage"] == "submission_window"


def test_open_orders_from_an_earlier_cycle_exit_1_with_the_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    message = "1 order(s) from an earlier cycle are still open at the broker: x (as_of 2026-09-29)"
    _canned(monkeypatch, PendingOrdersError(message))
    result = _invoke("--root", str(tmp_path))
    assert result.exit_code == 1
    assert message in result.stderr
    assert "partial report" not in result.stderr


def test_a_held_cycle_lock_exits_1_with_the_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    message = "another live cycle holds data/cycle.lock; not waiting, nothing submitted"
    _canned(monkeypatch, CycleLockedError(message))
    result = _invoke("--root", str(tmp_path))
    assert result.exit_code == 1
    assert message in result.stderr
    assert "partial report" not in result.stderr


def test_a_stale_as_of_exits_1(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    world = World()
    _use(monkeypatch, world)
    result = _invoke("--as-of", "2026-09-28", "--root", str(tmp_path))
    assert result.exit_code == 1
    assert "ValueError: as_of 2026-09-28 is not live" in result.stderr
    assert f"partial report is under {tmp_path / 'runs'}" in result.stderr
    assert world.snapshot_store.saved == []


def test_an_interrupt_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    _canned(monkeypatch, KeyboardInterrupt())
    result = _invoke()
    assert result.exit_code == 1
    assert "interrupted" in result.stderr


@pytest.mark.parametrize(
    ("report", "code"),
    [
        pytest.param(BASE, 1, id="good-cycle"),
        pytest.param(_submitted(SubmitStatus.REJECTED), 2, id="failed-legs"),
    ],
)
def test_an_unsaved_report_still_prints_the_summary(
    monkeypatch: pytest.MonkeyPatch, report: CycleReport, code: int
) -> None:
    error = ReportSaveError(report)
    error.__cause__ = OSError("disk full")
    _canned(monkeypatch, error)
    result = _invoke()
    assert result.exit_code == code
    assert result.stdout.startswith(f"outcome: {report.outcome.value}\n")
    assert "the cycle report was not saved: OSError('disk full')" in result.stderr


def test_the_summary_counts_error_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    candidate = Candidate(ticker="AAA", sector="Tech", side=Side.LONG, depth=1, composite=1.0)
    runs = tuple(
        RunRecord("AAA", AS_OF, index, None, "", {}, 0.0, error)
        for index, error in enumerate(["RuntimeError: x", None, "RuntimeError: y"])
    )
    name = NameResearch(candidate, runs, 0, None, None, None, Verdict.INSUFFICIENT)
    research = ResearchResult(as_of=AS_OF, names=(name,))
    _canned(monkeypatch, dataclasses.replace(BASE, research=research, research_reused=True))
    result = _invoke()
    assert "research: 1 names, 3 runs, error runs: 2 (reused)" in result.stdout


@pytest.mark.parametrize(
    ("approved", "halt", "line"),
    [
        pytest.param(True, False, "verdict: approved", id="approved"),
        pytest.param(False, False, "verdict: vetoed (1 violations)", id="vetoed"),
        pytest.param(False, True, "verdict: halted", id="halted"),
    ],
)
def test_the_summary_names_the_verdict(
    monkeypatch: pytest.MonkeyPatch, approved: bool, halt: bool, line: str
) -> None:
    breakdown = RiskBreakdown(0.0, 0.0, 0.0, 0.0, {}, {}, ())
    breakers = BreakerState(0.0, 0.0, daily_tripped=halt, drawdown_tripped=False)
    violations = () if approved or halt else (Violation("gross", 2.5, 2.0, "sum of |weight|"),)
    verdict = RiskVerdict(AS_OF, approved, halt, violations, breakdown, breakers)
    _canned(monkeypatch, dataclasses.replace(BASE, verdict=verdict))
    assert line in _invoke().stdout.splitlines()


def test_the_summary_says_when_the_drawdown_latch_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    breakdown = RiskBreakdown(0.0, 0.0, 0.0, 0.0, {}, {}, ())
    breakers = BreakerState(0.0, 0.21, daily_tripped=False, drawdown_tripped=True, terminal=True)
    verdict = RiskVerdict(AS_OF, False, True, (), breakdown, breakers)
    _canned(monkeypatch, dataclasses.replace(BASE, verdict=verdict))
    assert "verdict: halted (terminal drawdown latch, needs `hedge-fund breaker reset`)" in (
        _invoke().stdout.splitlines()
    )


@pytest.mark.parametrize(
    ("outcome", "line"),
    [
        pytest.param(
            CycleOutcome.FLATTENED_BREAKER,
            "verdict: halted, flattened (breaker) "
            "(terminal drawdown latch, needs `hedge-fund breaker reset`)",
            id="flatten",
        ),
        pytest.param(
            CycleOutcome.HALTED_COOLDOWN,
            "verdict: halted, cooling down (terminal drawdown latch, "
            "needs `hedge-fund breaker reset`)",
            id="cooldown",
        ),
    ],
)
def test_a_terminal_halt_does_not_look_like_an_ordinary_cooldown(
    monkeypatch: pytest.MonkeyPatch, outcome: CycleOutcome, line: str
) -> None:
    _canned(monkeypatch, dataclasses.replace(BASE, outcome=outcome, terminal=True))
    assert line in _invoke().stdout.splitlines()


def test_a_terminal_cooldown_from_a_real_cycle_says_so(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    flat = [
        AccountSnapshot(
            as_of=AS_OF - timedelta(days=days),
            observed_at=datetime.combine(AS_OF - timedelta(days=days), time(22), tzinfo=UTC),
            equity=equity,
            holdings=(),
        )
        for days, equity in ((2, 1_400_000.0), (1, 1_000_000.0))
    ]
    _use(monkeypatch, World(snapshot_store=InMemorySnapshotStore(flat)))
    (tmp_path / "prices.toml").write_text("fallback_run_cost = 1.0\n", encoding="utf-8")
    result = _invoke("--root", str(tmp_path), "--any-time")
    assert result.exit_code == 0, result.output
    assert "verdict: halted, cooling down (terminal drawdown latch" in result.stdout


# --- breaker reset ------------------------------------------------------------------------


def _reset(*args: str) -> Result:
    return runner.invoke(cli.app, ["breaker", "reset", *args])


def test_breaker_reset_writes_an_auditable_record_dated_today(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "clock", Clock(NIGHT))  # 2026-09-30 22:00 in New York
    result = _reset("--root", str(tmp_path))
    assert result.exit_code == 0, result.output
    assert "breaker reset at 2026-09-30" in result.stdout
    store = JsonBreakerResetStore(tmp_path)
    assert store.latest() == date(2026, 9, 30)
    [record] = (tmp_path / "breaker").iterdir()
    assert json.loads(record.read_text(encoding="utf-8")) == {
        "reset_at": "2026-09-30",
        "recorded_at": NIGHT.isoformat(),
    }


def test_breaker_reset_at_a_date(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cli, "clock", Clock(NIGHT))
    result = _reset("--at", "2026-09-15", "--root", str(tmp_path))
    assert result.exit_code == 0, result.output
    assert JsonBreakerResetStore(tmp_path).latest() == date(2026, 9, 15)


def test_breaker_reset_refuses_a_future_date(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "clock", Clock(NIGHT))
    result = _reset("--at", "2026-10-01", "--root", str(tmp_path))
    assert result.exit_code == 2
    assert "after today" in click.unstyle(result.output)
    assert not (tmp_path / "breaker").exists()


def test_breaker_reset_reports_a_failed_write(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "clock", Clock(NIGHT))
    (tmp_path / "breaker").write_text("not a directory", encoding="utf-8")
    result = _reset("--root", str(tmp_path))
    assert result.exit_code == 1
    assert "cannot record the breaker reset" in result.output


def test_every_halt_outcome_has_a_label() -> None:
    assert set(cli._HALT_VERDICTS) == HALT_OUTCOMES


@pytest.mark.parametrize(
    ("outcome", "line"),
    [
        pytest.param(
            CycleOutcome.FLATTENED_BREAKER, "verdict: halted, flattened (breaker)", id="flatten"
        ),
        pytest.param(CycleOutcome.HALTED_COOLDOWN, "verdict: halted, cooling down", id="cooldown"),
        pytest.param(CycleOutcome.HALTED_PREFLIGHT, "verdict: halted, preflight", id="preflight"),
    ],
)
def test_the_summary_names_a_breaker_cycle_as_halted(
    monkeypatch: pytest.MonkeyPatch, outcome: CycleOutcome, line: str
) -> None:
    _canned(monkeypatch, dataclasses.replace(BASE, outcome=outcome))  # verdict is None
    assert line in _invoke().stdout.splitlines()


def test_a_budget_prints_the_plan_and_the_spend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "prices.toml").write_text("fallback_run_cost = 1.0\n", encoding="utf-8")
    _use(monkeypatch, World())
    result = _invoke("--dry-run", "--budget", "12", "--root", str(tmp_path))
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert "research: 6 names, 12 runs, error runs: 0" in lines
    assert (
        "budget: $12.00, estimate $1.00/run (fallback, 0 samples), N×K 6×3 → 6×2, projected $12.00"
    ) in lines
    assert "  k 3→2: 6×3×$1.00=$18.00 > $12.00" in lines
    assert "spend: $0.00 over 12 runs, unknown cost: 12, over budget: no" in lines


def test_a_budget_skip_ends_nothing_to_do_and_prints_why(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "prices.toml").write_text("fallback_run_cost = 1.0\n", encoding="utf-8")
    world = World()
    _use(monkeypatch, world)
    result = _invoke("--budget", "1", "--root", str(tmp_path))
    assert result.exit_code == 0, result.output  # NOTHING_TO_DO exits 0, as it always has
    lines = result.stdout.splitlines()
    assert lines[0] == "outcome: nothing-to-do"
    assert (
        "budget: $1.00, estimate $1.00/run (fallback, 0 samples), N×K 6×3 → 0×2, "
        "projected $0.00, research skipped"
    ) in lines
    assert "  n 6→0: 6×2×$1.00=$12.00 > $1.00" in lines
    assert "spend: $0.00 over 0 runs, unknown cost: 0, over budget: no" in lines
    assert not any(line.startswith(("research:", "verdict:", "orders:")) for line in lines)
    assert world.broker.submitted == []
    assert world.gate.summaries == []


def test_k_below_min_valid_is_a_usage_error_and_the_cycle_does_not_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _canned(monkeypatch, BASE)
    result = _invoke("-k", "1", "--root", str(tmp_path))
    assert result.exit_code == 2, result.output
    assert "k=1 is below min_valid=2" in click.unstyle(result.stderr)
    assert calls == []


@pytest.mark.parametrize(("value", "code"), [("nan", 1), ("-1", 1), ("abc", 2)])
def test_a_bad_budget_fails_before_the_cycle_reads_the_broker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str, code: int
) -> None:
    world = World()
    _use(monkeypatch, world)
    result = _invoke("--dry-run", f"--budget={value}", "--root", str(tmp_path))
    assert result.exit_code == code, result.output
    if code == 1:  # check_budget fails at the inputs stage
        assert "BudgetError" in result.stderr
    assert world.broker.submitted == []


def test_a_budget_without_an_estimate_exits_1_with_a_budget_stage_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use(monkeypatch, World())
    result = _invoke("--dry-run", "--budget", "5", "--root", str(tmp_path))
    assert result.exit_code == 1
    assert "BudgetError: no run cost history and no fallback_run_cost" in result.stderr
    [path] = (tmp_path / "runs").iterdir()
    assert json.loads(path.read_text(encoding="utf-8"))["failed_stage"] == "budget"


def test_a_fred_failure_exits_1_with_a_clean_error_and_a_data_stage_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    error = MacroProviderError("fredgraph.csv?id=DGS10: HTTP 503; gave up after 3 retries")
    macro = FakeMacroProvider(MACRO, error=error)
    _use(monkeypatch, World(macro=macro))
    result = _invoke("--dry-run", "--root", str(tmp_path))
    assert result.exit_code == 1
    assert macro.calls
    stderr = click.unstyle(result.stderr)
    assert (
        "error: MacroProviderError: fredgraph.csv?id=DGS10: HTTP 503; gave up after 3 retries; "
        f"the partial report is under {tmp_path / 'runs'}"
    ) in stderr
    assert "Traceback" not in result.output
    [path] = (tmp_path / "runs").iterdir()
    assert json.loads(path.read_text(encoding="utf-8"))["failed_stage"] == "data"


@pytest.mark.parametrize(
    ("budget", "spend", "lines"),
    [
        pytest.param(
            BudgetPlan(
                1.0,
                Estimate(0.8, EstimateSource.HISTORY, 30),
                40,
                3,
                0,
                2,
                0.0,
                True,
                ("k 3→2: 40×3×$0.80=$96.00 > $1.00", "n 40→0: 40×2×$0.80=$64.00 > $1.00"),
            ),
            Spend(0.0, 0, 0, (), False),
            [
                "budget: $1.00, estimate $0.80/run (history, 30 samples), N×K 40×3 → 0×2, "
                "projected $0.00, research skipped",
                "  k 3→2: 40×3×$0.80=$96.00 > $1.00",
                "  n 40→0: 40×2×$0.80=$64.00 > $1.00",
                "spend: $0.00 over 0 runs, unknown cost: 0, over budget: no",
            ],
            id="skipped",
        ),
        pytest.param(
            None,
            Spend(1234.5, 120, 3, (), True),
            ["spend: $1,234.50 over 120 runs, unknown cost: 3, over budget: yes"],
            id="over",
        ),
    ],
)
def test_the_summary_shows_the_plan_and_the_spend(
    monkeypatch: pytest.MonkeyPatch,
    budget: BudgetPlan | None,
    spend: Spend,
    lines: list[str],
) -> None:
    _canned(monkeypatch, dataclasses.replace(BASE, budget=budget, spend=spend))
    output = _invoke().stdout.splitlines()
    for line in lines:
        assert line in output


def test_the_clock_is_utc_now() -> None:
    before = datetime.now(UTC)
    now = cli.clock()
    assert before <= now <= datetime.now(UTC)
    assert now.utcoffset() == timedelta(0)


# --- building the real adapters ----------------------------------------------------------


@pytest.fixture
def credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APCA_API_KEY_ID", "key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "secret")
    monkeypatch.setenv("SEC_USER_AGENT", "Test test@example.com")


def test_the_state_dir_is_injectable_then_xdg_then_the_home_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in ("HEDGE_FUND_STATE_DIR", "XDG_STATE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert cli.state_dir() == tmp_path / "home" / ".local" / "state" / "hedge-fund"
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
    assert cli.state_dir() == tmp_path / "xdg" / "hedge-fund"
    monkeypatch.setenv("HEDGE_FUND_STATE_DIR", str(tmp_path / "injected"))
    assert cli.state_dir() == tmp_path / "injected"


def test_a_relative_state_dir_is_refused_and_a_relative_xdg_home_ignored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("HEDGE_FUND_STATE_DIR", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", "relative/state")
    assert cli.state_dir() == tmp_path / "home" / ".local" / "state" / "hedge-fund"
    monkeypatch.setenv("HEDGE_FUND_STATE_DIR", "relative/injected")
    with pytest.raises(ValueError, match="absolute"):
        cli.state_dir()


@pytest.mark.usefixtures("credentials")
def test_build_deps_locks_per_account_under_the_state_dir_and_adopts_under_the_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HEDGE_FUND_STATE_DIR", str(tmp_path / "state"))
    deps = cli.build_deps(tmp_path / "root", tmp_path / "prices.toml")
    assert isinstance(deps.cycle_lock, FileCycleLock)
    assert deps.cycle_lock.path == tmp_path / "root" / "cycle.lock"  # the root lock stays
    assert deps.account_lock is not None
    lock = deps.account_lock("acct-1")
    assert isinstance(lock, FileCycleLock)
    assert lock.path == tmp_path / "state" / "locks" / "acct-1.lock"
    assert isinstance(deps.adoption, JsonAdoptionStore)
    deps_elsewhere = cli.build_deps(tmp_path / "other-root", tmp_path / "prices.toml")
    assert deps_elsewhere.account_lock is not None
    other_lock = deps_elsewhere.account_lock("acct-1")
    assert isinstance(other_lock, FileCycleLock)
    assert other_lock.path == lock.path  # two roots, one account, one lock file


@pytest.mark.usefixtures("credentials")
def test_build_deps_wires_the_real_adapters(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HEDGE_FUND_STATE_DIR", str(tmp_path / "state"))
    deps = cli.build_deps(tmp_path, tmp_path / "prices.toml")
    assert deps.price_table == PriceTable()
    assert deps.universe.name == "sp500"
    assert isinstance(deps.broker, AlpacaPaperBroker)
    assert isinstance(deps.researcher, TradingAgentsResearcher)
    assert isinstance(deps.research_store, JsonResearchStore)
    assert isinstance(deps.snapshot_store, JsonSnapshotStore)
    assert isinstance(deps.reset_store, JsonBreakerResetStore)
    assert isinstance(deps.gate, ConsoleApprovalGate)
    assert isinstance(deps.report_store, JsonCycleReportStore)
    assert isinstance(deps.macro, FredProvider)


@pytest.mark.usefixtures("credentials")
@pytest.mark.parametrize(
    ("unset", "message"),
    [
        pytest.param("APCA_API_KEY_ID", "APCA_API_KEY_ID is not set", id="alpaca-key"),
        pytest.param("APCA_API_SECRET_KEY", "APCA_API_SECRET_KEY is not set", id="alpaca-secret"),
        pytest.param("SEC_USER_AGENT", "SEC_USER_AGENT is not set", id="sec-user-agent"),
    ],
)
def test_missing_credentials_exit_1_before_any_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, unset: str, message: str
) -> None:
    monkeypatch.delenv(unset)
    calls = []
    monkeypatch.setattr(cli, "run_cycle", lambda *args, **kwargs: calls.append(args))
    result = _invoke("--root", str(tmp_path))
    assert result.exit_code == 1
    assert f"cannot start the cycle: {message}" in result.stderr
    assert calls == []
    assert not (tmp_path / "runs").exists()


@pytest.mark.usefixtures("credentials")
def test_a_malformed_price_table_exits_1_before_the_cycle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "prices.toml").write_text("not = [toml", encoding="utf-8")
    calls = []
    monkeypatch.setattr(cli, "run_cycle", lambda *args, **kwargs: calls.append(args))
    result = _invoke("--root", str(tmp_path))
    assert result.exit_code == 1
    assert "cannot start the cycle: " in result.stderr
    assert "malformed price file" in result.stderr
    assert calls == []
    assert not (tmp_path / "runs").exists()


def test_the_script_and_the_pixi_task_are_declared() -> None:
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["scripts"] == {"hedge-fund": "hedge_fund.cli:app"}
    pixi = tomllib.loads((REPO / "pixi.toml").read_text(encoding="utf-8"))
    assert pixi["tasks"]["cycle"] == "hedge-fund cycle"
