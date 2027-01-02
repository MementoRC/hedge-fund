"""The G100 paper book's monthly run (spec 3.2): SPY/TLT/GLD/SHY at 25% in its own paper account.

Every port is injected through ``G100Deps``; the CLI is the composition root. Steps, in order:
1 keys, options and terminal; 2 the book lock; 3 the G100 window; 4 as_of from a fresh fetch
of raw closes; 5 already submitted; 6 settle earlier orders and refuse while one is pending, then refuse a month the broker
already holds a G100 order for (another root); the window is re-checked before every POST;
7 the account read and tracking; 8 the plan; 9 the guards (the risk veto); 10 console
approval; 11 the window re-check; 12 submission; 13 the report. Steps 1-5 make no broker call.

Whatever happens, one G100Report is saved while the lock is held: a G100RefusedError with its
own status, any other ``Exception`` as ERROR, a ``KeyboardInterrupt`` as INTERRUPTED, naming
the failed stage; the original exception is then re-raised. Paper trading only.

Intent file: just before the first order is sent (step 12), an INTERRUPTED report naming every
prepared client order id is written as ``runs/<as_of>_<start>.intent.json``. If the process is
killed outright (no ``except`` runs), that file is the only record, and it counts as the month
used. If it cannot be written nothing is sent. Once the run's own report is saved the intent is
discarded (best effort; a stale one is ignored on load because the final report exists).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta

import pandas as pd

from hedge_fund.domain.account import AccountSnapshot
from hedge_fund.domain.g100 import (
    EXCLUDED_INCEPTION,
    EXCLUDED_LATE,
    G100_KEY_ID_ENV,
    G100_SECRET_KEY_ENV,
    G100_TICKERS,
    LATE_AFTER_WEEKDAYS,
    MAX_PRICE_WEIGHT,
    MIN_EQUITY_USD,
    TARGETS,
    TRACKED_WITHIN_WEEKDAYS,
    Approval,
    G100Leg,
    G100Report,
    G100Status,
    G100Tracking,
    TrackingExcluded,
)
from hedge_fund.domain.ledger import Fill, FillStatus, OrderState, SubmittedOrder
from hedge_fund.domain.orders import Holding, OrderPlan
from hedge_fund.domain.risk import Violation
from hedge_fund.engine.allocation.backtest import simulate
from hedge_fund.engine.allocation.g100_guards import check
from hedge_fund.engine.allocation.g100_plan import plan_rebalance
from hedge_fund.engine.allocation.g100_tracking import (
    G100_PAPER,
    inception,
    nav_points,
    slippage,
    track,
)
from hedge_fund.engine.allocation.g100_window import (
    closed_month_end,
    delay_weekdays,
    g100_fill_deadline,
    in_g100_window,
    month_end_evening,
    month_last_day,
)
from hedge_fund.engine.execution import MARKET_TZ, prepare_submission
from hedge_fund.engine.ledger.g100_submitted import (
    counts_as_submitted,
    g100_submitted_orders,
    previous_cycle_orders,
)
from hedge_fund.engine.ledger.open_order import is_open
from hedge_fund.engine.ledger.validate import to_fill
from hedge_fund.ports.account import SnapshotStore
from hedge_fund.ports.approval import ApprovalGate
from hedge_fund.ports.broker import Broker, OrderDataError
from hedge_fund.ports.data import DataProviderError
from hedge_fund.ports.etf_prices import EtfBarsProvider
from hedge_fund.ports.g100_reports import G100ReportStore
from hedge_fund.ports.ledger import FillStore
from hedge_fund.ports.lock import CycleLock
from hedge_fund.redaction import safe_lines, spells_credential
from hedge_fund.services.execution import execute_plan

FETCH_DAYS = 10  # calendar days of closes fetched, ending at the closed month's last day
MONTH_END_BAR_MISSING = "today's month-end bar not available yet; rerun later"
NO_CLOSED_MONTH_BAR = "no bar for the closed month"
INSPECT = "inspect in Alpaca"
PAST_DEADLINE = (
    "order still pending past the nominal deadline (a market holiday can cause this); "
    "inspect it in Alpaca before rerunning"
)
TRACKING_UNAVAILABLE = "tracking unavailable"


class G100RefusedError(RuntimeError):
    """The run refused (exit 1); ``status`` is the status its report was saved with."""

    def __init__(self, message: str, status: G100Status = G100Status.ERROR) -> None:
        super().__init__(message)
        self.status = status


class G100ReportSaveError(Exception):
    """The run finished but its report could not be saved; carries ``report``.

    ``__cause__`` is the store's exception.
    """

    def __init__(self, report: G100Report) -> None:
        super().__init__(f"the {report.status.value} G100 report could not be saved")
        self.report = report


@dataclass(frozen=True)
class G100Keys:
    """The G100 account's keys and the stock account's key id (only to refuse the same account)."""

    key_id: str | None
    secret_key: str | None
    stock_key_id: str | None


@dataclass(frozen=True)
class G100Options:
    """``any_time`` and ``as_of`` are allowed only with ``dry_run``; ``late`` lets a late run submit."""

    dry_run: bool = False
    any_time: bool = False
    late: bool = False
    as_of: date | None = None


@dataclass(frozen=True)
class G100Deps:
    """The ports one G100 run uses.

    ``make_broker(key_id, secret_key)`` is called only after the key check. ``fresh_bars(day)``
    (uncached) and ``cached_bars(day)`` (behind ``<root>/cache/etf-raw``) give price-only bars
    whose clock reads ``day``, so every bar dated before ``day`` is kept.
    """

    keys: G100Keys
    make_broker: Callable[[str, str], Broker]
    fresh_bars: Callable[[date], EtfBarsProvider]
    cached_bars: Callable[[date], EtfBarsProvider]
    now: Callable[[], datetime]
    gate: ApprovalGate
    is_interactive: Callable[[], bool]
    lock: CycleLock
    reports: G100ReportStore
    fills: FillStore
    snapshots: SnapshotStore


@dataclass
class _Run:
    """What the run has reached so far; ``stage`` names the step now running."""

    started_at: datetime
    dry_run: bool
    stage: str = "keys"
    as_of: date | None = None
    delay: int | None = None
    late: bool = False
    tracking_excluded: bool = False
    equity: float | None = None
    observed_at: datetime | None = None
    holdings: tuple[Holding, ...] = ()
    prices: Mapping[str, float] = field(default_factory=dict)
    plan: OrderPlan | None = None
    legs: tuple[G100Leg, ...] = ()
    planned_ids: tuple[str, ...] = ()
    interrupted: bool = False
    violations: tuple[Violation, ...] = ()
    approval: Approval = Approval.NOT_ASKED
    tracking: G100Tracking | TrackingExcluded | None = None
    intent: G100Report | None = None  # saved before the first order is sent

    def report(
        self, status: G100Status, error: BaseException | None, finished_at: datetime
    ) -> G100Report:
        """The report so far; ``failed_stage`` and ``error`` only when ``error`` is set."""
        return G100Report(
            status=status,
            as_of=self.as_of,
            started_at=self.started_at,
            finished_at=finished_at,
            dry_run=self.dry_run,
            late=self.late,
            tracking_excluded=self.tracking_excluded,
            delay_weekdays=self.delay,
            pre_trade_equity=self.equity,
            equity_observed_at=self.observed_at,
            holdings=self.holdings,
            reference_prices=self.prices,
            planned_orders=self.plan,
            orders=self.legs,
            planned_client_order_ids=self.planned_ids,
            execution_interrupted=self.interrupted,
            violations=self.violations,
            approval=self.approval,
            tracking=self.tracking,
            failed_stage=None if error is None else self.stage,
            error=None if error is None else f"{type(error).__name__}: {error}",
        )


def run_g100_cycle(deps: G100Deps, options: G100Options) -> G100Report:
    """Run the 13 steps once, save the report and return it.

    Returns SUBMITTED, NO_TRADES, DECLINED, VETOED or DRY_RUN. A refusal raises
    G100RefusedError (status ERROR, NO_TTY, WINDOW_CLOSED or PRICE_TOO_HIGH_FOR_FLOOR) after
    its report is saved; any other exception is saved as ERROR / INTERRUPTED and re-raised; if
    that save fails too, the failure is added to the original with ``add_note``. A finished
    run whose report cannot be saved raises G100ReportSaveError.
    """
    run = _Run(started_at=deps.now(), dry_run=options.dry_run)
    with ExitStack() as held:
        try:
            status = _steps(deps, run, options, held)
        except BaseException as error:
            if _save_failed(deps, run, error):
                _discard_intent(deps, run)
            raise
        report = run.report(status, None, deps.now())
        try:
            deps.reports.save(report)
        except Exception as save_error:
            raise G100ReportSaveError(report) from save_error
        _discard_intent(deps, run)
    return report


def _discard_intent(deps: G100Deps, run: _Run) -> None:
    """Best effort: the final report is saved, so the intent is redundant. A failed unlink
    leaves a stale intent that ``load_all`` drops because the final report exists."""
    if run.intent is None:
        return
    try:
        deps.reports.discard_intent(run.intent)
    except OSError:
        return


def _steps(deps: G100Deps, run: _Run, options: G100Options, held: ExitStack) -> G100Status:
    broker = _preflight(deps, run, options)
    run.stage = "lock"
    held.enter_context(deps.lock.hold())
    _check_window(run, options)
    as_of = _resolve_as_of(deps, run, options)
    run.stage = "already_submitted"
    reports = deps.reports.load_all()
    _check_not_submitted(reports, as_of)
    _settle(deps, run, broker, reports)
    _check_broker_month(run, broker, as_of)
    equity = _read_account(deps, run, broker, as_of)
    run.tracking = _track(deps, run, reports, as_of, equity)
    plan = _plan(run, as_of, equity)
    if run.violations:
        return G100Status.VETOED
    if options.dry_run:
        return G100Status.DRY_RUN
    if not plan.orders:
        return G100Status.NO_TRADES
    return _approve_and_submit(deps, run, broker, plan, equity)


def _save_failed(deps: G100Deps, run: _Run, error: BaseException) -> bool:
    """Save the failure report; False (and a note on ``error``) when that failed too."""
    if isinstance(error, G100RefusedError):
        status = error.status
    elif isinstance(error, Exception):
        status = G100Status.ERROR
    else:
        status = G100Status.INTERRUPTED
    try:
        deps.reports.save(run.report(status, error, deps.now()))
    except Exception as save_error:
        error.add_note(
            f"the G100 report could not be saved: {type(save_error).__name__}: {save_error}"
        )
        return False
    return True


def _preflight(deps: G100Deps, run: _Run, options: G100Options) -> Broker:
    """Step 1: the G100 keys (never the stock pair), the dry-run-only options, a terminal."""
    run.stage = "keys"
    key_id, secret_key = deps.keys.key_id, deps.keys.secret_key
    if not key_id or not secret_key:
        raise G100RefusedError(
            f"{G100_KEY_ID_ENV} and {G100_SECRET_KEY_ENV} must both be set; "
            "the stock APCA_* keys are never used"
        )
    if key_id == deps.keys.stock_key_id:
        raise G100RefusedError(
            f"{G100_KEY_ID_ENV} equals the stock APCA_API_KEY_ID: "
            "use the G100 paper account's own keys"
        )
    run.stage = "options"
    if not options.dry_run and (options.any_time or options.as_of is not None):
        raise G100RefusedError("--any-time and --as-of are allowed only with --dry-run")
    run.stage = "tty"
    if not options.dry_run and not deps.is_interactive():
        raise G100RefusedError(
            "no interactive terminal: a G100 run needs console approval", G100Status.NO_TTY
        )
    return deps.make_broker(key_id, secret_key)


def _check_window(run: _Run, options: G100Options) -> None:
    """Step 3: ``started_at`` on a weekday at or after 19:00 ET or before 09:25 ET, unless
    ``any_time``."""
    run.stage = "window"
    if options.any_time:
        return
    at = run.started_at
    if not in_g100_window(at):
        raise G100RefusedError(
            f"{at.astimezone(MARKET_TZ):%a %Y-%m-%d %H:%M} ET is outside the G100 window: run on "
            "a weekday at or after 19:00 ET or before 09:25 ET (--dry-run --any-time skips it)"
        )


def _resolve_as_of(deps: G100Deps, run: _Run, options: G100Options) -> date:
    """Step 4: as_of is the last raw bar of the closed month M, fetched fresh (spec 4.3).

    The fetch covers the FETCH_DAYS calendar days to M's last day (always inside M); its
    clock is that window's end, capped at the run's New York date, plus one day, so the
    month-end evening keeps today's bar (as_of + 1 day). A month-end-evening run without
    today's bar refuses and never falls back to an earlier bar.
    """
    run.stage = "as_of"
    on = run.started_at.astimezone(MARKET_TZ).date()
    if options.as_of is None:
        month_end = closed_month_end(run.started_at)
        expect_today = month_end_evening(run.started_at)
    else:
        month_end, expect_today = month_last_day(options.as_of), False
    provider = deps.fresh_bars(min(month_end, on) + timedelta(days=1))
    start = month_end - timedelta(days=FETCH_DAYS - 1)
    closes = provider.bars(G100_TICKERS, start, month_end).closes
    if closes.empty:
        raise G100RefusedError(f"{NO_CLOSED_MONTH_BAR} (none from {start} to {month_end})")
    last = pd.Timestamp(closes.index[-1])
    as_of = date(last.year, last.month, last.day)  # a real date, not pandas' Any (mypy)
    if expect_today and as_of != on:
        raise G100RefusedError(MONTH_END_BAR_MISSING)
    if options.as_of is not None and as_of != options.as_of:
        raise G100RefusedError(
            f"--as-of {options.as_of} is not the last bar of its month ({as_of} is)"
        )
    run.as_of = as_of
    run.prices = _closes_on(closes, as_of)
    run.delay = delay_weekdays(as_of, on)
    run.late = run.delay > LATE_AFTER_WEEKDAYS
    run.tracking_excluded = run.delay > TRACKED_WITHIN_WEEKDAYS
    if run.late and not options.dry_run and not options.late:
        raise G100RefusedError(
            f"as_of {as_of} is {run.delay} weekdays old, more than {LATE_AFTER_WEEKDAYS}: "
            "rerun with --late to submit"
        )
    return as_of


def _closes_on(closes: pd.DataFrame, as_of: date) -> dict[str, float]:
    """The four as_of closes; refused when one is missing, not finite or not positive."""
    row = closes.loc[pd.Timestamp(as_of)]
    prices = {ticker: float(row[ticker]) for ticker in G100_TICKERS}
    bad = [ticker for ticker, price in prices.items() if not (math.isfinite(price) and price > 0)]
    if bad:
        raise G100RefusedError(f"as_of {as_of} has no usable close for {', '.join(bad)}")
    return prices


def _check_not_submitted(reports: Sequence[G100Report], as_of: date) -> None:
    """Step 5: refuse a month a non-dry-run report already used (``counts_as_submitted``).

    Matched by calendar month: a run before the month-end bar exists takes an earlier as_of of
    the same month, and a rerun once that bar appears must not submit the month again.
    """
    month = (as_of.year, as_of.month)
    used = [
        report
        for report in reports
        if report.as_of is not None
        and (report.as_of.year, report.as_of.month) == month
        and counts_as_submitted(report)
    ]
    if used:
        first = used[0]
        raise G100RefusedError(
            f"as_of {as_of} is already submitted ({first.status.value} run started "
            f"{first.started_at.isoformat()}); the next run's settle reconciles it"
        )


def _settle(deps: G100Deps, run: _Run, broker: Broker, reports: Sequence[G100Report]) -> None:
    """Step 6, the first broker call: record a Fill for every leg that needs one and has none.

    Then refuse (nothing is planned) on an acknowledged NOT_FOUND or an order-data error
    ("inspect in Alpaca"), else while any earlier order is still pending, before or after its
    nominal ``g100_fill_deadline``. The message never says to cancel.
    """
    run.stage = "settle"
    orders = g100_submitted_orders(reports)
    recorded = {fill.client_order_id for fill in deps.fills.load_all()}
    at = deps.now()
    pending: list[tuple[SubmittedOrder, datetime]] = []
    problems: list[str] = []
    for client_order_id in sorted(orders.keys() - recorded):
        order = orders[client_order_id]
        deadline = g100_fill_deadline(order.started_at)
        outcome = _lookup(broker, order, deadline, at)
        if isinstance(outcome, _Settled):
            deps.fills.save(outcome.fill)
        elif isinstance(outcome, _Pending):
            pending.append((order, deadline))
        else:
            problems.append(f"{client_order_id} ({outcome.reason})")
    if problems:
        raise G100RefusedError(
            f"{len(problems)} earlier G100 order(s) cannot be settled: {'; '.join(problems)}; "
            f"{INSPECT}, nothing is planned"
        )
    if pending:
        raise G100RefusedError(_pending_message(pending, at))


def _check_broker_month(run: _Run, broker: Broker, as_of: date) -> None:
    """Step 6b: refuse a month the broker already holds a G100 order for, from any root.

    The lock and the reports are per root, so two roots on one paper account could both pass
    step 5. The broker is the record they share: every order id is ``hf-<as_of>-...``, so any
    order (of any status) whose id starts ``hf-<YYYY-MM>-`` means the month is used. The ids are
    never quoted back.
    """
    run.stage = "broker_month"
    prefix = f"hf-{as_of:%Y-%m}-"
    since = datetime(as_of.year, as_of.month, 1, tzinfo=UTC)
    if any(cid.startswith(prefix) for cid in broker.order_ids_since(since)):
        raise G100RefusedError(
            f"the broker already holds a G100 order for {as_of:%Y-%m} (another root on this "
            "account submitted it); nothing is planned"
        )


@dataclass(frozen=True)
class _Settled:
    """The order is final: ``fill`` is to be recorded."""

    fill: Fill


@dataclass(frozen=True)
class _Pending:
    """The order may still fill."""


@dataclass(frozen=True)
class _Unsettled:
    """The order cannot be settled; ``reason`` says why."""

    reason: str


def _lookup(
    broker: Broker, order: SubmittedOrder, deadline: datetime, at: datetime
) -> _Settled | _Pending | _Unsettled:
    """What settle does with one earlier order, given its nominal fill ``deadline``."""
    try:
        status = broker.order_status(order.request.client_order_id)
    except OrderDataError as exc:
        return _Unsettled(f"order data error: {exc}")
    if status.state is OrderState.NOT_FOUND and order.acknowledged:
        return _Unsettled("acknowledged but not found at the broker")
    if is_open(status.state, acknowledged=order.acknowledged, deadline=deadline, now=at):
        return _Pending()
    if status.state is OrderState.NOT_FOUND:
        return _Settled(_not_submitted(order, at))
    try:
        fill = to_fill(status, order.request, cycle_as_of=order.cycle_as_of, recorded_at=at)
    except ValueError as exc:
        return _Unsettled(f"order data error: {exc}")
    return _Settled(fill)


def _not_submitted(order: SubmittedOrder, at: datetime) -> Fill:
    """An unacknowledged id the broker does not know after its deadline: never placed."""
    request = order.request
    return Fill(
        client_order_id=request.client_order_id,
        broker_order_id=None,
        cycle_as_of=order.cycle_as_of,
        ticker=request.order.ticker,
        action=request.order.action,
        requested_shares=request.order.shares,
        filled_shares=0,
        avg_price=None,
        filled_at=None,
        status=FillStatus.NOT_SUBMITTED,
        recorded_at=at,
    )


def _pending_line(order: SubmittedOrder, deadline: datetime, at: datetime) -> str:
    cid = order.request.client_order_id
    if at >= deadline:
        return f"{cid}: {PAST_DEADLINE}"
    return f"{cid}: pending until its opening-auction fill (as_of {order.cycle_as_of})"


def _pending_message(pending: Sequence[tuple[SubmittedOrder, datetime]], at: datetime) -> str:
    listed = "; ".join(_pending_line(order, deadline, at) for order, deadline in pending)
    return (
        f"{len(pending)} earlier G100 order(s) still pending at the broker, "
        f"so no new orders: {listed}"
    )


def _read_account(deps: G100Deps, run: _Run, broker: Broker, as_of: date) -> float:
    """Step 7: equity and positions (cash = equity - positions at the as_of closes), the
    audit snapshot (non-dry-run only), then the MIN_EQUITY_USD and one-share floors."""
    run.stage = "account"
    equity = broker.account().equity
    run.observed_at = deps.now()
    holdings = broker.positions()
    _refuse_credential_symbols(holdings, deps.keys)
    run.holdings = holdings
    run.equity = equity
    if not run.dry_run:
        deps.snapshots.save(
            AccountSnapshot(
                as_of=as_of, observed_at=run.observed_at, equity=equity, holdings=run.holdings
            )
        )
    if equity < MIN_EQUITY_USD:
        raise G100RefusedError(
            f"pre-trade equity {equity:,.2f} is below MIN_EQUITY_USD {MIN_EQUITY_USD:,.2f}"
        )
    top = max(run.prices.values())
    if top / equity > MAX_PRICE_WEIGHT:
        raise G100RefusedError(
            f"one share at {top:,.2f} is {top / equity:.2%} of equity {equity:,.2f}, "
            f"over {MAX_PRICE_WEIGHT:.0%}",
            G100Status.PRICE_TOO_HIGH_FOR_FLOOR,
        )
    return equity


def _refuse_credential_symbols(holdings: Sequence[Holding], keys: G100Keys) -> None:
    """Refuse, before the snapshot or anything else is written, a broker symbol that holds a
    G100 key or any ``G100_APCA_*`` value, raw or as the report writes it (never quoted back)."""
    secrets = [key for key in (keys.key_id, keys.secret_key) if key is not None]
    for holding in holdings:
        if spells_credential(holding.ticker, secrets):
            raise G100RefusedError("a position symbol holds a configured credential")


def _track(
    deps: G100Deps, run: _Run, reports: Sequence[G100Report], as_of: date, equity: float
) -> G100Tracking | TrackingExcluded:
    """Step 7, monitoring only: the paper NAV against a simulated G100 since inception.

    A ``tracking_excluded`` run, and a run with no earlier inception (the inception cycle
    itself), are ``tracking: excluded``; the latter records its own as_of and equity. The
    simulation reads raw bars from inception to as_of through the book's cache, its clock at
    as_of + 1 day. Slippage covers every recorded fill of the previous submitted cycle,
    whichever run settled it; one unusable fill (``slippage`` raises ValueError) makes the whole
    block ``tracking unavailable``, deliberately: a bad fill is not left out. Tracking never
    aborts a run: a bars failure (DataProviderError) or unusable bars (ValueError from
    ``simulate`` / ``track``) is ``tracking unavailable``.
    """
    run.stage = "tracking"
    if run.tracking_excluded:
        return TrackingExcluded(EXCLUDED_LATE, None, None)
    start = inception(reports)
    if start is None or start[0] >= as_of:
        return TrackingExcluded(EXCLUDED_INCEPTION, as_of, equity)
    start_as_of, start_equity = start
    try:
        bars = deps.cached_bars(as_of + timedelta(days=1)).bars(G100_TICKERS, start_as_of, as_of)
        mix = simulate(bars.opens, bars.closes, G100_PAPER, start=start_as_of)
        return track(
            inception_as_of=start_as_of,
            inception_equity=start_equity,
            as_of=as_of,
            equity=equity,
            sim={point.date: point.nav for point in mix.nav},
            paper={**nav_points(reports), as_of: equity},
            holdings=run.holdings,
            prices=run.prices,
            slippages=_previous_slippages(deps, reports, as_of),
        )
    except (DataProviderError, ValueError) as exc:
        return TrackingExcluded(f"{TRACKING_UNAVAILABLE}: {exc}", None, None)


def _previous_slippages(
    deps: G100Deps, reports: Sequence[G100Report], as_of: date
) -> dict[str, float]:
    """Slippage of every recorded fill of the previous submitted cycle, whichever run settled it."""
    orders = previous_cycle_orders(reports, as_of)
    return {
        fill.client_order_id: slippage(fill, orders[fill.client_order_id].request.order.ref_price)
        for fill in deps.fills.load_all()
        if fill.client_order_id in orders and fill.filled_shares > 0
    }


def _plan(run: _Run, as_of: date, equity: float) -> OrderPlan:
    """Steps 8-9: the full rebalance, then the guards (any violation is a veto)."""
    run.stage = "plan"
    plan = plan_rebalance(TARGETS, run.holdings, run.prices, equity, as_of=as_of)
    run.plan = plan
    run.stage = "guards"
    run.violations = tuple(check(plan, run.holdings, run.prices, equity))
    return plan


def _approve_and_submit(
    deps: G100Deps, run: _Run, broker: Broker, plan: OrderPlan, equity: float
) -> G100Status:
    """Steps 10-12: console approval, the window re-check, then submission."""
    run.stage = "approval"
    approved = deps.gate.confirm(safe_lines(plan_summary(plan, equity)))
    run.approval = Approval.APPROVED if approved else Approval.DECLINED
    if not approved:
        return G100Status.DECLINED
    run.stage = "window_recheck"
    at = deps.now()
    if not in_g100_window(at):
        raise G100RefusedError(
            f"the G100 window closed before approval ({at.astimezone(MARKET_TZ):%H:%M} ET): "
            "nothing was submitted",
            G100Status.WINDOW_CLOSED,
        )
    if g100_fill_deadline(at) != g100_fill_deadline(run.started_at):
        raise G100RefusedError(
            "approval crossed into a new auction day (started "
            f"{run.started_at.astimezone(MARKET_TZ):%Y-%m-%d %H:%M} ET, approved "
            f"{at.astimezone(MARKET_TZ):%Y-%m-%d %H:%M} ET): nothing was submitted; rerun",
            G100Status.WINDOW_CLOSED,
        )
    _execute(deps, run, broker, plan)
    return G100Status.SUBMITTED


def _execute(deps: G100Deps, run: _Run, broker: Broker, plan: OrderPlan) -> None:
    """Step 12: the intent file, then ``execute_plan``.

    The intent (INTERRUPTED, every prepared id as sent-unacknowledged) is saved before the first
    order goes out, so a hard kill mid-submission still leaves a report for settle to reconcile;
    if it cannot be saved nothing is sent. If anything escapes ``execute_plan`` the same ids are
    recorded in the run's own report (``planned_ids``, ``interrupted``).
    """
    run.stage = "execution"
    prepared = prepare_submission(plan)
    requests = (*prepared.reducing, *prepared.opening)
    ids = tuple(request.client_order_id for request in requests)
    legs = tuple(
        G100Leg(request=request, status=None, broker_order_id=None, reason=None)
        for request in requests
    )
    intent = replace(
        run.report(G100Status.INTERRUPTED, None, deps.now()),
        orders=legs,
        planned_client_order_ids=ids,
        execution_interrupted=True,
    )
    deps.reports.save_intent(intent)
    run.intent = intent
    run.legs = legs
    try:
        execution = execute_plan(plan, broker, refuse_send=lambda: _window_closed(deps, run))
        run.legs = tuple(
            G100Leg(
                request=result.request,
                status=result.status,
                broker_order_id=result.broker_order_id,
                reason=result.reason,
            )
            for result in execution.results
        )
    except BaseException:
        run.interrupted = True
        run.planned_ids = ids
        raise


def _window_closed(deps: G100Deps, run: _Run) -> str | None:
    """Asked before every order is sent: why it must not go out (the window closed, or the
    auction day moved on), else None. A skipped order is never a sent one."""
    at = deps.now()
    if in_g100_window(at) and g100_fill_deadline(at) == g100_fill_deadline(run.started_at):
        return None
    return f"the G100 window closed before this order was sent ({at.astimezone(UTC):%H:%M} UTC)"


def plan_summary(plan: OrderPlan, equity: float) -> str:
    """The plain-text plan shown at the approval prompt (and printed by the CLI)."""
    lines = [f"G100 rebalance for as_of {plan.as_of}, pre-trade equity {equity:,.2f}"]
    lines += [
        f"  {order.action.value} {order.shares} {order.ticker} @ {order.ref_price:,.2f}"
        f" = {order.notional:,.2f}"
        for order in plan.orders
    ]
    lines += [f"  skipped {ticker}: {reason}" for ticker, reason in plan.skipped.items()]
    lines += [
        f"  residual {ticker}: {weight:+.4%}" for ticker, weight in plan.residual_weight.items()
    ]
    return "\n".join(lines) + "\n"
