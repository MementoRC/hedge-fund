"""Layer 6d pipeline cycle: one paper-trading run from the account read to execution.

Every stage runs over injected ports; the CLI (``hedge_fund.cli``) is the only composition
root. Whatever happens, one CycleReport is saved: a cycle that raises saves a partial
ERROR / INTERRUPTED report naming the failed stage, then re-raises.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta

import pandas as pd

from hedge_fund.domain.account import AccountSnapshot, Adoption
from hedge_fund.domain.approval import ApprovalDecision, ApprovalStatus
from hedge_fund.domain.cost import BudgetPlan, PriceTable, Spend
from hedge_fund.domain.cycle import CycleOptions, CycleOutcome, CycleReport
from hedge_fund.domain.execution import ExecutionReport, SubmitStatus
from hedge_fund.domain.fundamentals import FundamentalsSnapshot
from hedge_fund.domain.ledger import SubmittedOrder
from hedge_fund.domain.macro import MACRO_SERIES, RATE_SERIES, RISKOFF_SERIES
from hedge_fund.domain.orders import OrderPlan
from hedge_fund.domain.portfolio import TargetPortfolio
from hedge_fund.domain.research import ResearchResult
from hedge_fund.domain.risk import LatchState, LatchStatus, NavHistory, RiskFit, RiskVerdict
from hedge_fund.domain.shortlist import Shortlist
from hedge_fund.domain.snapshot import PriceSnapshot
from hedge_fund.engine.account import latch_points, nav_history
from hedge_fund.engine.account.history import since_reset
from hedge_fund.engine.cost import check_budget, estimate, history_costs, spend
from hedge_fund.engine.cost import plan as plan_budget
from hedge_fund.engine.dates import previous_weekday
from hedge_fund.engine.execution import (
    MARKET_OPEN,
    MARKET_TZ,
    SESSION_END,
    SESSION_START,
    in_session_window,
    prepare_submission,
    session_opened,
)
from hedge_fund.engine.execution.resulting import resulting_book
from hedge_fund.engine.factors.macro import macro_series_problem
from hedge_fund.engine.factors.score import score
from hedge_fund.engine.ledger.deadline import fill_deadline
from hedge_fund.engine.ledger.open_order import is_open
from hedge_fund.engine.ledger.submitted import submitted_orders
from hedge_fund.engine.orders import (
    DEFAULT_ORDERS,
    OrderParams,
    flatten_orders,
    generate_orders,
    order_prices,
)
from hedge_fund.engine.portfolio.alpha import DEFAULT_ALPHA, AlphaParams
from hedge_fund.engine.portfolio.correlation import DEFAULT_CORRELATION, CorrelationParams
from hedge_fund.engine.portfolio.fit_limits import DEFAULT_MARGIN
from hedge_fund.engine.portfolio.optimize import DEFAULT_OPTIMIZE, OptimizeParams
from hedge_fund.engine.portfolio.risk_model import DEFAULT_RISK, RiskParams
from hedge_fund.engine.research.conviction import DEFAULT_CONVICTION, ConvictionParams
from hedge_fund.engine.risk.breakers import (
    DEFAULT_BREAKERS,
    BreakerParams,
    check_breakers,
    drawdown_latch,
)
from hedge_fund.engine.risk.limits import DEFAULT_LIMITS, RiskLimits
from hedge_fund.engine.shortlist.select import DEFAULT_SHORTLIST, ShortlistParams, shortlist
from hedge_fund.ports.account import SnapshotStore
from hedge_fund.ports.adoption import AdoptionStore
from hedge_fund.ports.approval import ApprovalGate
from hedge_fund.ports.breaker import BreakerResetStore
from hedge_fund.ports.broker import Broker, OrderDataError
from hedge_fund.ports.cycle import CycleReportStore
from hedge_fund.ports.data import DataProvider
from hedge_fund.ports.fundamentals import FundamentalsProvider
from hedge_fund.ports.ledger import FillStore
from hedge_fund.ports.lock import AccountLock, CycleLock
from hedge_fund.ports.macro import MacroProvider, MacroProviderError
from hedge_fund.ports.research import Researcher, ResearchStore
from hedge_fund.services.account import read_snapshot
from hedge_fund.services.approval import request_approval
from hedge_fund.services.execution import execute_plan
from hedge_fund.services.fundamentals import build_fundamentals_snapshot
from hedge_fund.services.portfolio import build_portfolio, fetch_benchmark
from hedge_fund.services.research import research_shortlist
from hedge_fund.services.risk import assess_portfolio, fit_portfolio
from hedge_fund.services.snapshots import LOOKBACK_ROWS, build_snapshot, calendar_window
from hedge_fund.universe import Universe

HELD_PRICE_DAYS = 14  # calendar days of closes fetched for held names outside the snapshot
HISTORY_RUNS = 30  # stored run costs the budget estimate is the median of (newest first)
HISTORY_DATES = 60  # stored research dates read for them, at most (newest first)
# Splits fetched to restate share counts: back past the oldest cover date used (a stale-limit
# E, a year earlier E′, and the cover lag after each).
SPLIT_LOOKBACK = timedelta(days=3 * 365)

_NOT_APPROVED: Mapping[ApprovalStatus, CycleOutcome] = {
    ApprovalStatus.BLOCKED: CycleOutcome.BLOCKED,
    ApprovalStatus.NOTHING_TO_DO: CycleOutcome.NOTHING_TO_DO,
    ApprovalStatus.REJECTED: CycleOutcome.REJECTED,
}
_FLATTEN_FAILED = frozenset({SubmitStatus.REJECTED, SubmitStatus.ERROR})


class ReportSaveError(Exception):
    """The cycle finished but its report could not be saved; carries ``report``.

    ``__cause__`` is the store's exception.
    """

    def __init__(self, report: CycleReport) -> None:
        super().__init__(f"the {report.outcome.value} cycle report could not be saved")
        self.report = report


class SubmissionWindowError(RuntimeError):
    """Outside dry-run, ``now()`` is inside the weekday session window (decision 7)."""


class PendingOrdersError(RuntimeError):
    """Outside dry-run, orders an earlier cycle submitted are still open at the broker."""


class AdoptionRequiredError(RuntimeError):
    """An empty data root meets a broker account that already holds positions or open orders."""


class FlattenError(RuntimeError):
    """A breaker flatten leg came back REJECTED or ERROR; the next cycle retries the flatten."""


@dataclass(frozen=True)
class CycleParams:
    """Every engine param set the cycle passes on; defaults are the engine's own.

    ``fit_to_limits`` scales the proposed book down to the ``vol`` and ``name_risk`` limits
    (tightened by ``fit_margin``) before the risk check, which stays the backstop.
    """

    shortlist: ShortlistParams = DEFAULT_SHORTLIST
    conviction: ConvictionParams = DEFAULT_CONVICTION
    alpha: AlphaParams = DEFAULT_ALPHA
    risk: RiskParams = DEFAULT_RISK
    correlation: CorrelationParams = DEFAULT_CORRELATION
    optimize: OptimizeParams = DEFAULT_OPTIMIZE
    limits: RiskLimits = DEFAULT_LIMITS
    breakers: BreakerParams = DEFAULT_BREAKERS
    orders: OrderParams = DEFAULT_ORDERS
    fit_to_limits: bool = True
    fit_margin: float = DEFAULT_MARGIN


@dataclass(frozen=True)
class CycleDeps:
    """The ports one cycle runs over, its params, and the LLM price table (7c)."""

    universe: Universe
    prices: DataProvider
    fundamentals: FundamentalsProvider
    macro: MacroProvider
    researcher: Researcher
    research_store: ResearchStore
    broker: Broker
    snapshot_store: SnapshotStore
    gate: ApprovalGate
    report_store: CycleReportStore
    params: CycleParams = CycleParams()
    price_table: PriceTable = field(default_factory=PriceTable)
    reset_store: BreakerResetStore | None = None
    cycle_lock: CycleLock | None = None
    fills: FillStore | None = None  # settled orders (final) need no broker lookup
    account_lock: AccountLock | None = None  # per broker account, shared by every data root
    adoption: AdoptionStore | None = None  # None: no guard against an empty root


@dataclass
class _Run:
    """What the cycle has reached so far; ``stage`` names the stage now running."""

    as_of: date
    started_at: datetime
    dry_run: bool
    stage: str = "inputs"
    account: AccountSnapshot | None = None
    price_unresolved: Mapping[str, str] = field(default_factory=dict)
    fundamentals_unresolved: Mapping[str, str] = field(default_factory=dict)
    shortlist: Shortlist | None = None
    research: ResearchResult | None = None
    research_reused: bool = False
    target: TargetPortfolio | None = None
    verdict: RiskVerdict | None = None
    order_prices: Mapping[str, tuple[float, date]] | None = None
    plan: OrderPlan | None = None
    decision: ApprovalDecision | None = None
    execution: ExecutionReport | None = None
    execution_interrupted: bool = False
    planned_client_order_ids: tuple[str, ...] = ()
    budget: BudgetPlan | None = None
    spend: Spend | None = None
    risk_fit: RiskFit | None = None
    terminal: bool = False
    intent: CycleReport | None = None  # saved before the first order is sent

    def report(self, outcome: CycleOutcome, error: BaseException | None) -> CycleReport:
        """The report so far; ``failed_stage`` and ``error`` only when ``error`` is set."""
        return CycleReport(
            as_of=self.as_of,
            started_at=self.started_at,
            dry_run=self.dry_run,
            outcome=outcome,
            failed_stage=None if error is None else self.stage,
            error=None if error is None else f"{type(error).__name__}: {error}",
            account=self.account,
            price_unresolved=self.price_unresolved,
            fundamentals_unresolved=self.fundamentals_unresolved,
            shortlist=self.shortlist,
            research=self.research,
            research_reused=self.research_reused,
            target=self.target,
            verdict=self.verdict,
            order_prices=self.order_prices,
            plan=self.plan,
            decision=self.decision,
            execution=self.execution,
            execution_interrupted=self.execution_interrupted,
            planned_client_order_ids=self.planned_client_order_ids,
            budget=self.budget,
            spend=self.spend,
            risk_fit=self.risk_fit,
            terminal=self.terminal,
        )


def run_cycle(
    deps: CycleDeps,
    *,
    as_of: date,
    today: date,
    options: CycleOptions,
    now: Callable[[], datetime],
    data: PlanData | None = None,
) -> CycleReport:
    """Run one cycle for ``as_of``, save its report and return it.

    ``data`` is the ``plan_data`` result for ``as_of`` when the caller (the backtest) already
    has it; the data stage then reuses it instead of fetching again.

    ``as_of`` is ``today``, or the previous weekday while ``started_at`` is before the 09:30
    New York open on ``today``: after it the account's equity is no longer that day's close.
    ``today`` is the date ``research_shortlist`` checks ``as_of`` against; ``now`` is read
    for ``started_at``, the account read and each submission-window check (and, once, for
    the open-orders check when an earlier non-dry-run report exists). Outside dry-run, a
    cycle whose plan would submit raises PendingOrdersError, before the approval, while an
    earlier cycle's orders (other than this plan's own ids) are still open at the broker;
    re-running the same ``as_of`` after an interrupted execution is still allowed. A stage
    raising an ``Exception`` (ERROR) or a ``KeyboardInterrupt`` (INTERRUPTED) saves a
    partial report with ``failed_stage`` and ``error`` and re-raises the original exception;
    if that save fails too, the failure is added to it with ``add_note``. A completed cycle
    whose report cannot be saved raises ReportSaveError carrying the report.

    Outside dry-run, with ``deps.cycle_lock`` set, the whole cycle (account read to
    submission) runs under that exclusive lock; while another live cycle holds it this one
    raises CycleLockedError at once: nothing is read, submitted or reported.

    Outside dry-run, with ``deps.account_lock`` set, the cycle also holds the lock of the
    broker's account (the lock lives outside the data root, so two roots on one account
    exclude each other), and with ``deps.adoption`` set an empty root over an account that
    holds positions or open orders raises AdoptionRequiredError unless ``options.adopt_account``
    (see ``_check_adoption``); both happen before anything is read, submitted or reported.
    """
    if options.dry_run:
        return _run_and_save(deps, as_of=as_of, today=today, options=options, now=now, data=data)
    with ExitStack() as held:
        if deps.cycle_lock is not None:
            held.enter_context(deps.cycle_lock.hold())
        _hold_account(deps, held, options=options, now=now)
        return _run_and_save(deps, as_of=as_of, today=today, options=options, now=now, data=data)


def _hold_account(
    deps: CycleDeps, held: ExitStack, *, options: CycleOptions, now: Callable[[], datetime]
) -> None:
    """The per-account lock (every data root on the account shares it), then the adoption guard.

    Both are off while ``deps.account_lock`` / ``deps.adoption`` are None. The account id is
    the broker's; one that is missing raises ValueError (nothing is read, sent or reported).
    """
    if deps.account_lock is None and deps.adoption is None:
        return
    account_id = deps.broker.account().account_id
    if account_id is None:
        raise ValueError("the broker's account endpoint reported no account id")
    if deps.account_lock is not None:
        held.enter_context(deps.account_lock(account_id).hold())
    if deps.adoption is not None:
        _check_adoption(deps, deps.adoption, account_id, options=options, now=now)


def _check_adoption(
    deps: CycleDeps,
    store: AdoptionStore,
    account_id: str,
    *,
    options: CycleOptions,
    now: Callable[[], datetime],
) -> None:
    """Refuse an empty root over a busy account unless a human adopted it.

    ``options.adopt_account`` records the marker (once; never overwritten) and lets the run
    go on. Without it, a root with a marker, a snapshot, a live report or an unreadable report
    goes on; an empty root over an account with positions or open orders raises
    AdoptionRequiredError, before any snapshot or report is written (a refusal must not
    create the history that would lift it). A flat account with no open orders is not refused.
    """
    marker = store.load(account_id)
    if options.adopt_account and marker is None:
        store.save(Adoption(account_id=account_id, adopted_at=now()))
        return
    if marker is not None or _root_has_history(deps):
        return
    positions, open_orders = len(deps.broker.positions()), deps.broker.open_order_count()
    if positions or open_orders:
        raise AdoptionRequiredError(
            f"account {account_id} holds {positions} position(s) and {open_orders} open "
            "order(s), but this root has no snapshot or report of it; if this root should take "
            "the account over, rerun with --adopt-account"
        )


def _root_has_history(deps: CycleDeps) -> bool:
    """A snapshot, a non-dry-run report or an unreadable report: the root has run live before."""
    if deps.snapshot_store.snapshots():
        return True
    load = deps.report_store.load_all()
    return bool(load.unreadable) or any(not report.dry_run for report in load.reports)


def _run_and_save(
    deps: CycleDeps,
    *,
    as_of: date,
    today: date,
    options: CycleOptions,
    now: Callable[[], datetime],
    data: PlanData | None,
) -> CycleReport:
    run = _Run(as_of=as_of, started_at=now(), dry_run=options.dry_run)
    try:
        outcome = _cycle(deps, run, today=today, options=options, now=now, data=data)
    except BaseException as error:
        failed = CycleOutcome.ERROR if isinstance(error, Exception) else CycleOutcome.INTERRUPTED
        try:
            deps.report_store.save(run.report(failed, error))
        except Exception as save_error:
            error.add_note(
                f"the cycle report could not be saved: {type(save_error).__name__}: {save_error}"
            )
        else:
            _discard_intent(deps, run)
        raise
    report = run.report(outcome, None)
    try:
        deps.report_store.save(report)
    except Exception as save_error:
        raise ReportSaveError(report) from save_error
    _discard_intent(deps, run)
    return report


def _discard_intent(deps: CycleDeps, run: _Run) -> None:
    """Best effort: the run's own report is saved, so its intent is redundant. A failed
    unlink leaves a stale intent that ``load_all`` drops because the final report exists."""
    if run.intent is None:
        return
    try:
        deps.report_store.discard_intent(run.intent)
    except OSError:
        return


def _cycle(
    deps: CycleDeps,
    run: _Run,
    *,
    today: date,
    options: CycleOptions,
    now: Callable[[], datetime],
    data: PlanData | None,
) -> CycleOutcome:
    """Steps 0-12; the caller saves the report (step 13).

    A budget that fits no name (7c) ends the cycle NOTHING_TO_DO after the shortlist: no
    portfolio, no orders, no approval, no broker write. A dry run ends before the approval
    and the open-orders check (no ``order_status`` lookup).

    A LATCHED drawdown latch replaces steps 4-12: a book that is not flat is flattened
    (FLATTENED_BREAKER), a flat one cools down (HALTED_COOLDOWN). The daily-loss breaker
    halts (HALTED_PREFLIGHT) only while ARMED. A terminal latch (``run.terminal``, reported)
    stays LATCHED until a human ``breaker reset``: the replay then starts at the latest reset
    date (``deps.reset_store``), so the all-time high, the peak and the terminal flag restart.
    """
    _check_live(run.as_of, today)
    _check_not_a_moving_read(run.as_of, today, run.started_at)
    _check_k(options.k, deps.params.conviction.min_valid)
    if options.budget is not None:
        check_budget(options.budget)
    run.stage = "account"
    current = read_snapshot(deps.broker, as_of=run.as_of, now=now)
    run.account = current
    if not options.dry_run:
        deps.snapshot_store.save(current)
    run.stage = "nav"
    reset = None if deps.reset_store is None else deps.reset_store.latest()
    snapshots = since_reset((*deps.snapshot_store.snapshots(), current), reset, as_of=run.as_of)
    nav = nav_history(snapshots, as_of=run.as_of)
    points = latch_points(snapshots, as_of=run.as_of)
    run.stage = "preflight"
    latch = drawdown_latch(points, params=deps.params.breakers)
    state = check_breakers(nav, latch, params=deps.params.breakers)
    if latch.status is LatchStatus.LATCHED:
        run.terminal = latch.terminal
        return _flatten_or_cool_down(deps, run, current, options=options, now=now)
    if state.daily_tripped:
        return CycleOutcome.HALTED_PREFLIGHT
    planned = _plan(deps, run, current, nav, latch, today=today, options=options, data=data)
    if planned is None:
        return CycleOutcome.NOTHING_TO_DO
    verdict, plan = planned
    if options.dry_run:
        return CycleOutcome.DRY_RUN
    return _approve_and_execute(deps, run, verdict, plan, options=options, now=now)


def _plan(
    deps: CycleDeps,
    run: _Run,
    current: AccountSnapshot,
    nav: NavHistory,
    latch: LatchState,
    *,
    today: date,
    options: CycleOptions,
    data: PlanData | None,
) -> tuple[RiskVerdict, OrderPlan] | None:
    """Steps 4-10: data, shortlist, research, portfolio, risk, prices and orders.

    None when a budget skip (7c) stops the cycle after the shortlist.
    """
    params = deps.params
    run.stage = "data"
    if data is None:
        data = plan_data(deps, run.as_of)
    run.price_unresolved = data.price_unresolved
    run.fundamentals_unresolved = data.fundamentals_unresolved
    snapshot = data.prices
    run.stage = "shortlist"
    candidates = select_shortlist(deps, data)
    run.shortlist = candidates
    run.stage = "research"
    research = _research(deps, run, candidates, today=today, options=options)
    if research is None:
        return None
    run.research = research
    run.stage = "portfolio"
    benchmark = fetch_benchmark(deps.prices, run.as_of, lookback_days=params.risk.lookback)
    target = build_portfolio(
        research,
        snapshot,
        benchmark,
        alpha=params.alpha,
        risk=params.risk,
        correlation=params.correlation,
        optimize=params.optimize,
    )
    run.target = target
    run.stage = "risk"
    if params.fit_to_limits:
        target, run.risk_fit = fit_portfolio(
            target,
            snapshot,
            benchmark,
            limits=params.limits,
            risk=params.risk,
            margin=params.fit_margin,
        )
        run.target = target
    verdict = assess_portfolio(
        target,
        snapshot,
        benchmark,
        nav=nav,
        latch=latch,
        limits=params.limits,
        breakers=params.breakers,
        risk=params.risk,
    )
    run.verdict = verdict
    run.stage = "prices"
    prices = _order_prices(deps.prices, snapshot, target, current, as_of=run.as_of)
    run.order_prices = prices
    run.stage = "orders"
    sizing = {ticker: price for ticker, (price, _) in prices.items()}
    plan = generate_orders(
        target, verdict, current.holdings, sizing, current.equity, params=params.orders
    )
    resulting = resulting_book(target, plan)
    if resulting is not target:
        # deferred flip open legs leave their names flat: the veto must hold on that book too
        run.stage = "risk"
        after = assess_portfolio(
            resulting,
            snapshot,
            benchmark,
            nav=nav,
            latch=latch,
            limits=params.limits,
            breakers=params.breakers,
            risk=params.risk,
        )
        if not after.approved:
            verdict = run.verdict = after
            run.stage = "orders"
            plan = generate_orders(
                target, verdict, current.holdings, sizing, current.equity, params=params.orders
            )
    run.plan = plan
    return verdict, plan


def _approve_and_execute(
    deps: CycleDeps,
    run: _Run,
    verdict: RiskVerdict,
    plan: OrderPlan,
    *,
    options: CycleOptions,
    now: Callable[[], datetime],
) -> CycleOutcome:
    """Steps 11-12: window check, open-orders check, approval, window re-check on APPROVED,
    then execution.

    The open-orders check runs only for a plan that would submit (not blocked, not empty).
    """
    _check_window(run, options, now)
    if plan.blocked is None and plan.orders:
        _check_pending(deps, run, plan, now)
    run.stage = "approval"
    decision = request_approval(verdict, plan, deps.gate)
    run.decision = decision
    if decision.status is not ApprovalStatus.APPROVED:
        return _NOT_APPROVED[decision.status]
    _check_window(run, options, now)  # a human may have answered after 09:25 ET
    run.stage = "execution"
    _execute(deps, run, plan)
    return CycleOutcome.SUBMITTED


def _flatten_or_cool_down(
    deps: CycleDeps,
    run: _Run,
    current: AccountSnapshot,
    *,
    options: CycleOptions,
    now: Callable[[], datetime],
) -> CycleOutcome:
    """The drawdown latch is LATCHED: close a book that is not flat, else cool down.

    The flatten is the risk engine's own action: no planning, no LLM, no approval gate, so
    nothing can veto it (``run.verdict`` and ``run.decision`` stay unset). A dry run builds
    the plan and stops (DRY_RUN). A closed submission window (checked before any price is
    fetched) or orders an earlier cycle left open hold it for the next cycle (HALTED_COOLDOWN). A REJECTED or ERROR leg raises
    FlattenError; a held name with no close within 7 days raises ValueError.
    """
    if not current.holdings:
        return CycleOutcome.HALTED_COOLDOWN
    if not options.dry_run and _window_closed(run, options, now) is not None:
        return CycleOutcome.HALTED_COOLDOWN  # before any price fetch: nothing to submit yet
    run.stage = "flatten"
    tickers = [holding.ticker for holding in current.holdings]
    prices = _held_prices(deps.prices, tickers, as_of=run.as_of)
    run.order_prices = prices
    orders = flatten_orders(current.holdings, {t: price for t, (price, _) in prices.items()})
    plan = OrderPlan(
        as_of=run.as_of, orders=tuple(orders), skipped={}, residual_weight={}, blocked=None
    )
    run.plan = plan
    if options.dry_run:
        return CycleOutcome.DRY_RUN
    if _open_orders(deps, run, plan, now):
        return CycleOutcome.HALTED_COOLDOWN
    # prices and lookups took time: the window may have closed since the first check
    if _window_closed(run, options, now) is not None:
        return CycleOutcome.HALTED_COOLDOWN
    # _open_orders and _window_closed move the stage; a failed leg reports "flatten"
    run.stage = "flatten"
    execution = _execute(deps, run, plan)
    failed = [result for result in execution.results if result.status in _FLATTEN_FAILED]
    if failed:
        listed = ", ".join(
            f"{r.request.client_order_id} ({r.status.value}: {r.reason})" for r in failed
        )
        raise FlattenError(f"{len(failed)} flatten order(s) failed: {listed}")
    return CycleOutcome.FLATTENED_BREAKER


def _execute(deps: CycleDeps, run: _Run, plan: OrderPlan) -> ExecutionReport:
    """The intent report, then ``execute_plan`` into ``run.execution``.

    The intent (INTERRUPTED, every planned id as sent-unacknowledged) is saved before the
    first order goes out, so a hard kill or a failed final save still leaves a record the
    next cycle's open-orders check and settle see; if it cannot be saved nothing is sent.
    If ``execute_plan`` raises, the run records the plan's ids in its own report.
    """
    ids = _planned_ids(plan)
    intent = replace(
        run.report(CycleOutcome.INTERRUPTED, None),
        execution_interrupted=True,
        planned_client_order_ids=ids,
    )
    deps.report_store.save_intent(intent)
    run.intent = intent
    try:
        execution = execute_plan(plan, deps.broker)
    except BaseException:
        run.execution_interrupted = True
        run.planned_client_order_ids = ids
        raise
    run.execution = execution
    return execution


def _check_window(run: _Run, options: CycleOptions, now: Callable[[], datetime]) -> None:
    """Decision 7: refuse, with a fresh ``now()``, inside the weekday session window."""
    at = _window_closed(run, options, now)
    if at is not None:
        raise SubmissionWindowError(
            f"{at.astimezone(MARKET_TZ):%a %Y-%m-%d %H:%M} ET is inside the weekday session "
            f"window {SESSION_START:%H:%M}-{SESSION_END:%H:%M} ET: opg orders must be "
            "submitted before 09:25 ET or after the close"
        )


def _window_closed(
    run: _Run, options: CycleOptions, now: Callable[[], datetime]
) -> datetime | None:
    """The fresh ``now()`` when it is inside the weekday session window (submission is
    closed), else None; with ``any_time``, None without reading the clock."""
    if options.any_time:
        return None
    run.stage = "submission_window"
    at = now()
    return at if in_session_window(at) else None


def _check_pending(
    deps: CycleDeps, run: _Run, plan: OrderPlan, now: Callable[[], datetime]
) -> None:
    """Refuse while an earlier cycle's orders may still fill: opg orders queued for another
    ``as_of`` are invisible to the account read, so this cycle would size against flat
    holdings and double the book past what the risk veto approved.
    """
    still_open = _open_orders(deps, run, plan, now)
    if still_open:
        listed = ", ".join(
            f"{order.request.client_order_id} (as_of {order.cycle_as_of})" for order in still_open
        )
        raise PendingOrdersError(
            f"{len(still_open)} order(s) from an earlier cycle are still open at the broker: "
            f"{listed}; settle or wait for the open before running another cycle"
        )


def _open_orders(
    deps: CycleDeps, run: _Run, plan: OrderPlan, now: Callable[[], datetime]
) -> list[SubmittedOrder]:
    """Earlier cycles' orders still open at the broker, by client_order_id.

    Looks up, at the broker, every id of the earlier non-dry-run reports that has no recorded
    fill (``deps.fills``), whatever its fill deadline (a market holiday can leave an opg order
    pending past it), leaving out this plan's own ids (a re-run of the same ``as_of`` keeps
    the broker's DUPLICATE path). The deadline only ends the wait on an unacknowledged id the
    broker does not know (``is_open``). ``now`` is read only when such reports exist. An
    unreadable report may hold a sent order, so any of them raises PendingOrdersError (fail
    closed).
    """
    run.stage = "pending_orders"
    load = deps.report_store.load_all()
    if load.unreadable:
        names = ", ".join(sorted(load.unreadable))
        raise PendingOrdersError(
            f"{len(load.unreadable)} earlier cycle report(s) are unreadable and may hold a "
            f"submitted order: {names}; fix or remove them before running another cycle"
        )
    reports = [r for r in load.reports if not r.dry_run]
    if not reports:
        return []
    at = now()
    orders, _ = submitted_orders(reports)
    settled = (
        set() if deps.fills is None else {fill.client_order_id for fill in deps.fills.load_all()}
    )
    skipped = set(_planned_ids(plan)) | settled
    return [
        orders[cid]
        for cid in sorted(orders.keys() - skipped)
        if _is_open(deps.broker, orders[cid], at)
    ]


def _is_open(broker: Broker, order: SubmittedOrder, now: datetime) -> bool:
    """Settle's reading of the broker's answer; a malformed one counts as open."""
    try:
        status = broker.order_status(order.request.client_order_id)
    except OrderDataError:
        return True
    return is_open(
        status.state,
        acknowledged=order.acknowledged,
        deadline=fill_deadline(order.started_at),
        now=now,
    )


def _planned_ids(plan: OrderPlan) -> tuple[str, ...]:
    """The plan's client_order_ids in submission order; ``()`` if it cannot be prepared."""
    try:
        prepared = prepare_submission(plan)
    except ValueError:
        return ()
    return tuple(request.client_order_id for request in (*prepared.reducing, *prepared.opening))


@dataclass(frozen=True)
class PlanData:
    """Step 4's output: the priced snapshot, the fundamentals for the priced names, the gaps,
    and the macro series over the price window."""

    prices: PriceSnapshot
    fundamentals: FundamentalsSnapshot
    price_unresolved: Mapping[str, str]
    fundamentals_unresolved: Mapping[str, str]
    macro: pd.DataFrame


def _require_usable_macro(macro: pd.DataFrame, as_of: date) -> None:
    """Raise MacroProviderError unless the rate and risk-off series can give a beta for some
    ticker: see ``macro_series_problem`` (too few finite values before ``as_of``, or constant)."""
    if macro.empty:
        raise MacroProviderError("macro frame is empty")
    for name in (RATE_SERIES, RISKOFF_SERIES):
        if name not in macro.columns:
            raise MacroProviderError(f"macro series {name} is missing")
        reason = macro_series_problem(macro[name], as_of)
        if reason is not None:
            raise MacroProviderError(f"macro series {name} {reason}")


def plan_data(deps: CycleDeps, as_of: date) -> PlanData:
    """Step 4: prices for the universe, the macro series over the same calendar window, then
    fundamentals for the names that have prices.

    A macro fetch failure or an unusable macro frame (empty, a required series missing,
    without enough finite values before ``as_of``, or constant) raises MacroProviderError:
    the cycle fails, with no fallback.
    """
    prices = build_snapshot(deps.prices, deps.universe.tickers, as_of)
    macro = deps.macro.series(MACRO_SERIES, as_of - calendar_window(LOOKBACK_ROWS), as_of)
    _require_usable_macro(macro, as_of)
    priced = [ticker for ticker in prices.snapshot.sectors if ticker not in prices.unresolved]
    splits = deps.prices.splits(priced, as_of - SPLIT_LOOKBACK, as_of)
    fundamentals = build_fundamentals_snapshot(
        deps.fundamentals, priced, as_of, ciks=deps.universe.ciks, splits=splits
    )
    return PlanData(
        prices=prices.snapshot,
        fundamentals=fundamentals.snapshot,
        price_unresolved=prices.unresolved,
        fundamentals_unresolved=fundamentals.unresolved,
        macro=macro,
    )


def select_shortlist(deps: CycleDeps, data: PlanData) -> Shortlist:
    """Step 5: score the snapshot (price, fundamental and macro factors) and pick the
    candidates."""
    return shortlist(
        score(data.prices, data.fundamentals, macro=data.macro), params=deps.params.shortlist
    )


def _research(
    deps: CycleDeps, run: _Run, candidates: Shortlist, *, today: date, options: CycleOptions
) -> ResearchResult | None:
    """Step 6: reuse today's stored research if it matches (decision 2), else research the
    shortlist and save the result (a cache, so dry runs save too).

    With ``options.budget`` the ``budget`` stage first cuts K, then N (7c). A plan that
    leaves no name returns None (the cycle stops) and saves nothing, so a later cycle still
    researches. ``run.spend`` covers the runs made here (none when reused or skipped).
    """
    table = deps.price_table
    min_k = None if options.budget is None else min(deps.params.conviction.min_valid, options.k)
    stored = None if options.fresh_research else deps.research_store.load(run.as_of)
    if stored is not None and _reusable(stored, candidates, k=options.k, min_k=min_k):
        run.research_reused = True
        run.spend = spend((), table, options.budget)
        return stored
    k, planned = options.k, candidates
    if options.budget is not None:
        budget = _budget(deps, run, candidates, budget=options.budget, k=options.k, today=today)
        if budget.skipped:
            run.spend = spend((), table, options.budget)
            return None
        k = budget.k
        planned = Shortlist(
            as_of=candidates.as_of,
            candidates=candidates.candidates[: budget.n],
            trimmed=candidates.trimmed,
        )
    result = research_shortlist(
        deps.researcher,
        planned,
        k=k,
        max_workers=options.max_workers,
        params=deps.params.conviction,
        today=today,
    )
    run.spend = spend(
        (record for name in result.names for record in name.runs), table, options.budget
    )
    deps.research_store.save(result)
    return result


def _reusable(stored: ResearchResult, candidates: Shortlist, *, k: int, min_k: int | None) -> bool:
    """No error run, and: without a budget (``min_k`` None) the shortlist's tickers in its
    order with ``k`` runs per name; with one, a non-empty prefix of them with at least
    ``min_k`` runs per name (what a budgeted cycle stores).
    """
    names = stored.names
    tickers = [name.candidate.ticker for name in names]
    wanted = [c.ticker for c in candidates.candidates]
    if min_k is None:
        shaped = tickers == wanted and all(len(name.runs) == k for name in names)
    else:
        shaped = (
            bool(tickers)
            and tickers == wanted[: len(tickers)]
            and all(len(name.runs) >= min_k for name in names)
        )
    return shaped and all(record.error is None for name in names for record in name.runs)


def _budget(
    deps: CycleDeps,
    run: _Run,
    candidates: Shortlist,
    *,
    budget: float,
    k: int,
    today: date,
) -> BudgetPlan:
    """The ``budget`` stage, before any LLM call: ``research_shortlist``'s live-date check,
    the per-run estimate (median of the newest ``HISTORY_RUNS`` known run costs from the
    stored research, else the table's fallback; BudgetError with neither) and the plan.
    The stage is reset to ``research`` afterwards.
    """
    run.stage = "budget"
    _check_live(candidates.as_of, today)
    table = deps.price_table
    history = history_costs(_history(deps.research_store, run.as_of), table, window=HISTORY_RUNS)
    planned = plan_budget(
        budget,
        estimate(history, table.fallback_run_cost),
        n=len(candidates.candidates),
        k=k,
        min_k=deps.params.conviction.min_valid,
    )
    run.budget = planned
    run.stage = "research"
    return planned


def _history(store: ResearchStore, as_of: date) -> Iterator[ResearchResult]:
    """Stored results newest first, at most ``HISTORY_DATES`` dates, ``as_of`` itself skipped.

    Lazy, so ``history_costs`` stops the loads once it has its costs. Best effort: a date
    whose stored file is malformed (``load`` raises ValueError) is skipped.
    """
    days = [day for day in reversed(store.dates()) if day != as_of][:HISTORY_DATES]
    for day in days:
        result = _load_or_none(store, day)
        if result is not None:
            yield result


def _load_or_none(store: ResearchStore, day: date) -> ResearchResult | None:
    try:
        return store.load(day)
    except ValueError:
        return None


def _order_prices(
    provider: DataProvider,
    snapshot: PriceSnapshot,
    target: TargetPortfolio,
    current: AccountSnapshot,
    *,
    as_of: date,
) -> dict[str, tuple[float, date]]:
    """Step 9: a price for every target and held name; held names outside the snapshot
    are fetched over the last ``HELD_PRICE_DAYS`` calendar days.
    """
    needed = sorted(
        {position.ticker for position in target.positions}
        | {holding.ticker for holding in current.holdings}
    )
    closes = snapshot.closes
    missing = [ticker for ticker in needed if ticker not in closes.columns]
    if missing:
        fetched = provider.closes(missing, as_of - timedelta(days=HELD_PRICE_DAYS), as_of)
        closes = pd.concat([closes, fetched], axis=1)
    return order_prices(closes, needed, as_of=as_of)


def _held_prices(
    provider: DataProvider, tickers: Sequence[str], *, as_of: date
) -> dict[str, tuple[float, date]]:
    """A price for every held name, from closes over the last ``HELD_PRICE_DAYS`` calendar
    days; ``order_prices`` raises ValueError for one with no close within 7 days."""
    closes = provider.closes(tickers, as_of - timedelta(days=HELD_PRICE_DAYS), as_of)
    return order_prices(closes, tickers, as_of=as_of)


def _check_not_a_moving_read(as_of: date, today: date, started_at: datetime) -> None:
    """The cycle dates the broker's equity with ``as_of``: after the open it is not a close."""
    if as_of != today and session_opened(today, started_at):
        raise ValueError(
            f"as_of {as_of} is not live: it is the previous weekday, but today's session "
            f"opened at {MARKET_OPEN:%H:%M} New York time; use as_of {today}"
        )


def _check_k(k: int, min_valid: int) -> None:
    """Fewer runs than ``min_valid`` leave every verdict INSUFFICIENT: an empty book."""
    if k < min_valid:
        raise ValueError(
            f"k={k} is below min_valid={min_valid}: every verdict would be INSUFFICIENT "
            "and the cycle would plan to sell the whole book"
        )


def _check_live(as_of: date, today: date) -> None:
    """``research_shortlist``'s rule, checked before any broker read."""
    earliest = previous_weekday(today)
    if not earliest <= as_of <= today:
        raise ValueError(f"as_of {as_of} is not live: must be between {earliest} and {today}")
