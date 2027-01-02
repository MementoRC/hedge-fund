"""The G100 run, steps 1-4 and 7-13 (spec 3.2, 4.1, 4.3, 5): offline, one test per path."""

from __future__ import annotations

import dataclasses
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from hedge_fund.adapters.account import JsonSnapshotStore
from hedge_fund.adapters.account.file_lock import FileCycleLock
from hedge_fund.adapters.g100 import JsonG100ReportStore
from hedge_fund.domain.execution import SubmitStatus
from hedge_fund.domain.g100 import G100_TICKERS, Approval, G100Status
from hedge_fund.domain.orders import OrderAction
from hedge_fund.engine.ledger.g100_submitted import counts_as_submitted, g100_submitted_orders
from hedge_fund.ports.broker import BrokerError
from hedge_fund.ports.data import DataProviderError
from hedge_fund.ports.etf_prices import EtfBars
from hedge_fund.ports.lock import CycleLockedError
from hedge_fund.services import g100_cycle
from hedge_fund.services.g100_cycle import (
    MONTH_END_BAR_MISSING,
    NO_CLOSED_MONTH_BAR,
    G100Keys,
    G100Options,
    G100RefusedError,
    G100ReportSaveError,
    run_g100_cycle,
)
from tests.cycle_world import Clock
from tests.g100_world import (
    APRIL_MIDDAY,
    APRIL_MORNING,
    KEY_ID,
    KEYS,
    MARCH_31,
    MARCH_EVENING,
    SECRET,
    STOCK_KEY_ID,
    BrokenReportStore,
    G100World,
    HardKill,
)


@pytest.fixture
def world(tmp_path: Path) -> G100World:
    return G100World(root=tmp_path, now=Clock(MARCH_EVENING))


def _only(world: G100World):
    [report] = world.reports()
    return report


def _closes(world: G100World, day: date) -> pd.Series:
    return world.data.closes.loc[pd.Timestamp(day)]


class _LateAnswer:
    """Approves, but only once the clock has moved on to ``later``."""

    def __init__(self, clock: Clock, later: datetime) -> None:
        self.clock = clock
        self.later = later

    def confirm(self, summary: str) -> bool:
        self.clock.times = [self.later]
        return True


# --- outcomes ----------------------------------------------------------------------------


def test_a_first_run_from_cash_buys_25_percent_of_each_and_submits(world: G100World) -> None:
    report = world.run()

    assert report.status is G100Status.SUBMITTED
    assert (report.as_of, report.delay_weekdays, report.late, report.tracking_excluded) == (
        MARCH_31,
        0,
        False,
        False,
    )
    assert report.pre_trade_equity == 100_000.0
    assert report.approval is Approval.APPROVED
    plan = report.planned_orders
    assert plan is not None
    closes = _closes(world, MARCH_31)
    assert {order.ticker for order in plan.orders} == set(G100_TICKERS)
    for order in plan.orders:
        assert order.action is OrderAction.BUY
        assert order.ref_price == closes[order.ticker]
        assert order.shares == math.floor(25_000.0 / closes[order.ticker])
    assert report.reference_prices == {ticker: closes[ticker] for ticker in G100_TICKERS}
    assert [leg.status for leg in report.orders] == [SubmitStatus.ACCEPTED] * 4
    assert world.alpaca.posted == [leg.request.client_order_id for leg in report.orders]
    assert world.reports() == (report,)
    assert len(list((world.root / "account").glob("*.json"))) == 1
    assert world.fresh_days == [MARCH_31 + timedelta(days=1)]  # the raw fetch's clock: as_of + 1
    assert "G100 rebalance for as_of 2025-03-31" in world.gate.summaries[0]
    with FileCycleLock(world.root).hold():  # released after the run
        pass


def test_the_report_file_is_named_by_as_of_and_the_utc_start(world: G100World) -> None:
    world.run()

    assert [path.name for path in (world.root / "runs").iterdir()] == [
        "2025-03-31_20250331T233000Z.json"
    ]


def test_a_dry_run_plans_and_guards_but_sends_nothing(world: G100World) -> None:
    report = world.run(APRIL_MIDDAY, dry_run=True, any_time=True)

    assert (report.status, report.dry_run) == (G100Status.DRY_RUN, True)
    assert report.planned_orders is not None
    assert report.planned_orders.orders
    assert report.approval is Approval.NOT_ASKED
    assert world.gate.summaries == []
    assert world.alpaca.posted == []
    assert report.orders == ()
    assert not (world.root / "account").exists()


def test_a_dry_run_needs_no_terminal_and_skips_the_late_refusal(world: G100World) -> None:
    world.interactive = False

    report = world.run(datetime(2025, 4, 14, 23, 30, tzinfo=UTC), dry_run=True)

    assert (report.status, report.late, report.delay_weekdays) == (G100Status.DRY_RUN, True, 10)


def test_a_declined_plan_sends_nothing(world: G100World) -> None:
    world.answer(False)

    report = world.run()

    assert (report.status, report.approval) == (G100Status.DECLINED, Approval.DECLINED)
    assert world.alpaca.posted == []
    assert report.orders == ()


def test_a_book_on_target_is_no_trades_without_a_prompt(world: G100World) -> None:
    closes = _closes(world, MARCH_31)
    world.alpaca.positions = {t: math.floor(25_000.0 / closes[t]) for t in G100_TICKERS}

    report = world.run()

    assert report.status is G100Status.NO_TRADES
    assert report.planned_orders is not None
    assert report.planned_orders.orders == ()
    assert set(report.planned_orders.skipped) == set(G100_TICKERS)
    assert world.gate.summaries == []
    assert world.alpaca.posted == []


def test_a_guard_violation_vetoes_without_a_prompt(world: G100World) -> None:
    world.alpaca.positions = {"QQQ": 5}

    report = world.run()

    assert report.status is G100Status.VETOED
    assert [violation.check for violation in report.violations] == ["ticker:QQQ"]
    assert world.gate.summaries == []
    assert world.alpaca.posted == []


def test_all_legs_rejected_is_still_submitted(world: G100World) -> None:
    world.alpaca.reject_sides = {"buy"}

    report = world.run()

    assert report.status is G100Status.SUBMITTED
    rejected = (SubmitStatus.REJECTED, "insufficient buying power")
    assert {
        leg.request.client_order_id: (leg.status, leg.reason) for leg in report.orders
    } == dict.fromkeys(world.alpaca.posted, rejected)
    assert len(report.orders) == 4


def test_a_broker_error_on_submit_is_an_error_leg_and_the_status_stays_submitted(
    world: G100World,
) -> None:
    world.alpaca.post_status = 400

    report = world.run()

    assert report.status is G100Status.SUBMITTED
    errored = {
        leg.request.client_order_id: (leg.status, leg.reason or "")
        for leg in report.orders
        if leg.status is SubmitStatus.ERROR
    }
    assert set(errored) == set(world.alpaca.posted)
    assert len(errored) == 4
    assert all(
        status is SubmitStatus.ERROR and "400" in reason for status, reason in errored.values()
    )


def test_a_rejected_sell_skips_the_buys(world: G100World) -> None:
    world.alpaca.positions = {"SPY": 400}
    world.alpaca.reject_sides = {"sell"}

    report = world.run()

    assert report.status is G100Status.SUBMITTED
    assert [leg.request.order.action for leg in report.orders][0] is OrderAction.SELL
    assert [leg.status for leg in report.orders] == [
        SubmitStatus.REJECTED,
        SubmitStatus.SKIPPED,
        SubmitStatus.SKIPPED,
        SubmitStatus.SKIPPED,
    ]
    assert world.alpaca.posted == [report.orders[0].request.client_order_id]


# --- step 1: keys, options, terminal -----------------------------------------------------


@pytest.mark.parametrize(
    "keys",
    [
        G100Keys(None, SECRET, STOCK_KEY_ID),
        G100Keys(KEY_ID, None, STOCK_KEY_ID),
        G100Keys("", SECRET, STOCK_KEY_ID),
    ],
)
def test_missing_g100_keys_refuse_before_the_broker_is_built(
    world: G100World, keys: G100Keys
) -> None:
    world.keys = keys

    with pytest.raises(G100RefusedError, match="must both be set"):
        world.run()

    report = _only(world)
    assert (report.status, report.failed_stage, report.as_of) == (G100Status.ERROR, "keys", None)
    assert world.brokers == []
    assert world.alpaca.calls == []
    assert world.fresh_days == []


def test_the_stock_key_id_is_refused(world: G100World) -> None:
    world.keys = G100Keys(STOCK_KEY_ID, SECRET, STOCK_KEY_ID)

    with pytest.raises(G100RefusedError, match="equals the stock APCA_API_KEY_ID"):
        world.run()

    assert world.brokers == []


@pytest.mark.parametrize("option", [{"any_time": True}, {"as_of": date(2025, 2, 28)}])
def test_any_time_and_as_of_need_a_dry_run(world: G100World, option: dict) -> None:
    with pytest.raises(G100RefusedError, match="allowed only with --dry-run"):
        world.run(**option)

    assert _only(world).failed_stage == "options"
    assert world.brokers == []


def test_no_terminal_is_refused_up_front_as_no_tty(world: G100World) -> None:
    world.interactive = False

    with pytest.raises(G100RefusedError) as refused:
        world.run()

    assert refused.value.status is G100Status.NO_TTY
    assert (_only(world).status, _only(world).failed_stage) == (G100Status.NO_TTY, "tty")
    assert world.brokers == []
    assert world.alpaca.calls == []


# --- steps 2-4 and their order -----------------------------------------------------------


def test_the_pre_broker_refusals_come_in_spec_order(world: G100World) -> None:
    world.keys = G100Keys(None, SECRET, STOCK_KEY_ID)
    world.interactive = False
    world.fresh_error = DataProviderError("yfinance down")
    with pytest.raises(G100RefusedError, match="must both be set"):
        world.run(APRIL_MIDDAY)
    world.keys = KEYS
    with pytest.raises(G100RefusedError, match="no interactive terminal"):
        world.run(APRIL_MIDDAY + timedelta(minutes=1))
    world.interactive = True
    with FileCycleLock(world.root).hold(), pytest.raises(CycleLockedError):
        world.run(APRIL_MIDDAY + timedelta(minutes=2))
    with pytest.raises(G100RefusedError, match="outside the G100 window"):
        world.run(APRIL_MIDDAY + timedelta(minutes=3))
    with pytest.raises(DataProviderError, match="yfinance down"):
        world.run(datetime(2025, 4, 1, 23, 30, tzinfo=UTC))

    assert [report.failed_stage for report in world.reports()] == [
        "keys",
        "tty",
        "lock",
        "window",
        "as_of",
    ]
    assert world.alpaca.calls == []
    assert world.fresh_days == [date(2025, 4, 1)]


def test_outside_the_window_is_refused_even_for_a_dry_run_without_any_time(
    world: G100World,
) -> None:
    with pytest.raises(G100RefusedError, match="outside the G100 window"):
        world.run(APRIL_MIDDAY, dry_run=True)

    assert world.fresh_days == []
    assert world.alpaca.calls == []


@pytest.mark.parametrize(
    ("at", "delay", "late", "excluded"),
    [
        pytest.param(MARCH_EVENING, 0, False, False, id="month-end-evening"),
        pytest.param(APRIL_MORNING, 1, False, False, id="next-morning"),
        pytest.param(datetime(2025, 4, 2, 12, 30, tzinfo=UTC), 2, False, True, id="two-days"),
        pytest.param(datetime(2025, 4, 14, 23, 30, tzinfo=UTC), 10, True, True, id="mid-evening"),
        pytest.param(datetime(2025, 4, 15, 12, 30, tzinfo=UTC), 11, True, True, id="mid-morning"),
    ],
)
def test_the_closed_month_and_the_late_and_excluded_flags(
    world: G100World, at: datetime, delay: int, late: bool, excluded: bool
) -> None:
    world.answer(False)

    report = world.run(at, late=True)

    assert (report.as_of, report.delay_weekdays, report.late, report.tracking_excluded) == (
        MARCH_31,
        delay,
        late,
        excluded,
    )
    assert world.fresh_days == [date(2025, 4, 1)]


def test_a_late_run_without_late_is_refused(world: G100World) -> None:
    with pytest.raises(G100RefusedError, match="rerun with --late"):
        world.run(datetime(2025, 4, 14, 23, 30, tzinfo=UTC))

    report = _only(world)
    assert (report.failed_stage, report.late, report.delay_weekdays) == ("as_of", True, 10)
    assert world.alpaca.calls == []


def test_a_missing_month_end_bar_refuses_then_the_next_morning_uses_the_previous_month(
    world: G100World,
) -> None:
    day = pd.Timestamp(MARCH_31)
    world.data = EtfBars(world.data.opens.drop(day), world.data.closes.drop(day))

    with pytest.raises(G100RefusedError) as refused:
        world.run()
    assert str(refused.value) == MONTH_END_BAR_MISSING
    assert world.alpaca.calls == []

    report = world.run(APRIL_MORNING)

    assert (report.status, report.as_of, report.delay_weekdays) == (
        G100Status.SUBMITTED,
        date(2025, 3, 28),
        2,
    )
    assert (report.late, report.tracking_excluded) == (False, True)


def test_no_bar_for_the_closed_month_is_refused(world: G100World) -> None:
    world.data = EtfBars(world.data.opens.loc[:"2025-03-20"], world.data.closes.loc[:"2025-03-20"])

    with pytest.raises(G100RefusedError, match=NO_CLOSED_MONTH_BAR):
        world.run(APRIL_MORNING)

    assert _only(world).failed_stage == "as_of"
    assert world.alpaca.calls == []


@pytest.mark.parametrize("bad", [math.nan, 0.0, -1.0])
def test_an_unusable_as_of_close_is_refused(world: G100World, bad: float) -> None:
    closes = world.data.closes.copy()
    closes.loc[pd.Timestamp(MARCH_31), "SHY"] = bad
    world.data = EtfBars(world.data.opens, closes)

    with pytest.raises(G100RefusedError, match="no usable close for SHY"):
        world.run()

    assert _only(world).as_of == MARCH_31
    assert world.alpaca.calls == []


def test_as_of_with_a_dry_run_must_be_the_last_bar_of_its_month(world: G100World) -> None:
    with pytest.raises(G100RefusedError, match="not the last bar of its month"):
        world.run(APRIL_MIDDAY, dry_run=True, any_time=True, as_of=date(2025, 3, 28))

    report = world.run(
        APRIL_MIDDAY + timedelta(minutes=1), dry_run=True, any_time=True, as_of=date(2025, 2, 28)
    )

    assert (report.status, report.as_of) == (G100Status.DRY_RUN, date(2025, 2, 28))
    assert world.fresh_days[-1] == date(2025, 3, 1)


# --- step 7: the account floors -----------------------------------------------------------


def test_equity_below_the_floor_is_refused(world: G100World) -> None:
    world.alpaca.equity = 40_000.0

    with pytest.raises(G100RefusedError, match="below MIN_EQUITY_USD"):
        world.run()

    report = _only(world)
    assert (report.status, report.failed_stage, report.pre_trade_equity) == (
        G100Status.ERROR,
        "account",
        40_000.0,
    )
    assert world.alpaca.posted == []


def test_a_share_above_1pp_of_equity_is_price_too_high_for_the_floor(world: G100World) -> None:
    world.alpaca.equity = 60_000.0
    world.data = EtfBars(  # SPY near 1,000: one share is well over 1% of 60,000
        world.data.opens.assign(SPY=world.data.opens["SPY"] * 10),
        world.data.closes.assign(SPY=world.data.closes["SPY"] * 10),
    )

    with pytest.raises(G100RefusedError) as refused:
        world.run()

    assert refused.value.status is G100Status.PRICE_TOO_HIGH_FOR_FLOOR
    assert _only(world).status is G100Status.PRICE_TOO_HIGH_FOR_FLOOR
    assert world.alpaca.posted == []


@pytest.mark.parametrize(
    ("equity", "spy_factor"),
    [
        pytest.param(40_000.0, 1, id="below-min-equity"),
        pytest.param(60_000.0, 10, id="price-too-high-for-floor"),
    ],
)
def test_the_snapshot_is_saved_before_the_floor_refusals(
    world: G100World, equity: float, spy_factor: int
) -> None:
    world.alpaca.equity = equity
    world.data = EtfBars(
        world.data.opens.assign(SPY=world.data.opens["SPY"] * spy_factor),
        world.data.closes.assign(SPY=world.data.closes["SPY"] * spy_factor),
    )

    with pytest.raises(G100RefusedError):
        world.run()

    [snapshot] = JsonSnapshotStore(world.root).snapshots()
    assert (snapshot.as_of, snapshot.equity) == (MARCH_31, equity)


@pytest.mark.parametrize(
    ("secret", "ticker"),
    [
        pytest.param(SECRET, f"X-{SECRET}", id="raw"),
        pytest.param("ab\\ncd", "ab\ncd", id="escape-built"),
    ],
)
def test_r11_a_position_symbol_echoing_a_credential_is_refused_before_any_write(
    world: G100World, secret: str, ticker: str
) -> None:
    world.keys = G100Keys(key_id=KEY_ID, secret_key=secret, stock_key_id=STOCK_KEY_ID)
    world.alpaca.positions = {ticker: 3}

    with pytest.raises(BrokerError, match="symbol holds a credential") as refused:
        world.run()  # the broker refuses its own key first; the cycle checks every other value

    assert secret not in str(refused.value)
    assert not (world.root / "account").exists()
    assert world.alpaca.posted == []


def test_r12_a_symbol_holding_any_g100_env_value_is_refused_before_any_write(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("G100_APCA_EXTRA_TOKEN", "extra-token-r12")
    world.alpaca.positions = {"X-extra-token-r12": 3}

    with pytest.raises(G100RefusedError, match="configured credential") as refused:
        world.run()

    assert "extra-token-r12" not in str(refused.value)
    assert not (world.root / "account").exists()


def test_r12_a_symbol_the_report_spells_with_raw_non_ascii_and_an_escaped_surrogate_is_refused(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("G100_APCA_EXTRA_TOKEN", "\u00e9\\ud800x")  # literal backslash-u
    world.alpaca.positions = {"\u00e9\ud800x": 3}

    with pytest.raises(G100RefusedError, match="configured credential"):
        world.run()

    assert not (world.root / "account").exists()


def test_r13_a_symbol_the_ascii_json_spells_as_the_credential_is_refused_before_any_write(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("G100_APCA_EXTRA_TOKEN", "\\u00e9x")  # literal backslash-u
    world.alpaca.positions = {"\u00e9x": 3}

    with pytest.raises(G100RefusedError, match="configured credential"):
        world.run()

    assert not (world.root / "account").exists()


def test_r15_a_g100_order_of_the_month_at_the_broker_from_another_root_refuses_before_any_send(
    world: G100World,
) -> None:
    world.alpaca.foreign_orders = [{"client_order_id": "hf-2025-03-31-SPY-buy-7"}]

    with pytest.raises(G100RefusedError, match="broker already holds a G100 order") as refused:
        world.run()

    assert "hf-2025" not in str(refused.value)
    assert world.alpaca.posted == []
    assert _intents(world) == []
    assert _only(world).status is G100Status.ERROR
    assert not (world.root / "account").exists()


def test_r15_an_order_of_another_month_at_the_broker_does_not_refuse(world: G100World) -> None:
    world.alpaca.foreign_orders = [
        {"client_order_id": "hf-2025-02-28-SPY-buy-7"},
        {"client_order_id": "manual-2025-03-31"},
    ]

    assert world.run().status is G100Status.SUBMITTED


def test_r15_the_auction_deadline_is_enforced_before_each_post(world: G100World) -> None:
    closed = datetime(2025, 4, 1, 13, 30, tzinfo=UTC)  # 09:30 EDT: the window has closed

    def clock() -> datetime:
        return closed if len(world.alpaca.posted) >= 2 else MARCH_EVENING

    world.now = clock  # type: ignore[assignment]

    report = world.run()

    assert len(world.alpaca.posted) == 2
    assert report.status is G100Status.SUBMITTED
    assert [leg.status for leg in report.orders] == [
        SubmitStatus.ACCEPTED,
        SubmitStatus.ACCEPTED,
        SubmitStatus.SKIPPED,
        SubmitStatus.SKIPPED,
    ]
    assert all("window" in (leg.reason or "") for leg in report.orders[2:])
    assert set(g100_submitted_orders([report])) == set(world.alpaca.posted)


def test_r14_the_approval_preview_is_masked_as_a_whole(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = "G100 rebalance for as_of 2025-03-31"  # noqa: S105  # nosec B105 (fake key)
    monkeypatch.setenv("G100_APCA_EXTRA_TOKEN", token)

    world.run()

    assert world.gate.summaries
    assert all(token not in summary for summary in world.gate.summaries)


# --- steps 11-13 --------------------------------------------------------------------------


def test_a_window_closed_by_approval_time_submits_nothing(world: G100World) -> None:
    world.gate = _LateAnswer(world.now, datetime(2025, 4, 1, 13, 30, tzinfo=UTC))  # 09:30 EDT

    with pytest.raises(G100RefusedError, match="window closed") as refused:
        world.run()

    assert refused.value.status is G100Status.WINDOW_CLOSED
    report = _only(world)
    assert (report.status, report.approval) == (G100Status.WINDOW_CLOSED, Approval.APPROVED)
    assert world.alpaca.posted == []
    assert report.orders == ()


@pytest.mark.parametrize(
    ("raised", "status"),
    [
        (KeyboardInterrupt(), G100Status.INTERRUPTED),
        (RuntimeError("socket died"), G100Status.ERROR),
    ],
)
def test_a_crash_mid_submission_records_every_prepared_id_as_sent(
    world: G100World, raised: BaseException, status: G100Status
) -> None:
    world.alpaca.post_error = raised

    with pytest.raises(type(raised)):
        world.run()

    report = _only(world)
    assert (report.status, report.failed_stage, report.execution_interrupted) == (
        status,
        "execution",
        True,
    )
    assert len(report.planned_client_order_ids) == 4
    assert report.planned_client_order_ids == tuple(
        leg.request.client_order_id for leg in report.orders
    )
    assert all(leg.status is None for leg in report.orders)


def test_an_approval_that_crossed_into_a_new_auction_day_sends_nothing(world: G100World) -> None:
    # started 19:30 ET on 03-31 (auction 04-01); approved 19:30 ET on 04-01 (auction 04-02)
    world.gate = _LateAnswer(world.now, datetime(2025, 4, 1, 23, 30, tzinfo=UTC))

    with pytest.raises(G100RefusedError, match="new auction day") as refused:
        world.run()

    assert refused.value.status is G100Status.WINDOW_CLOSED
    assert world.alpaca.posted == []
    assert _intents(world) == []
    assert _only(world).status is G100Status.WINDOW_CLOSED


def test_an_approval_within_the_same_auction_day_still_submits(world: G100World) -> None:
    world.gate = _LateAnswer(world.now, datetime(2025, 4, 1, 13, 0, tzinfo=UTC))  # 09:00 EDT

    assert world.run().status is G100Status.SUBMITTED
    assert len(world.alpaca.posted) == 4


def test_an_interrupt_after_the_orders_went_out_still_records_every_planned_id(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the interrupt lands while the result legs are built, after execute_plan returned
    real_leg = g100_cycle.G100Leg
    built: list[object] = []

    def leg(**kwargs: object) -> object:
        if len(built) == 4:  # the four intent legs are built; this is the first result leg
            raise KeyboardInterrupt
        built.append(kwargs)
        return real_leg(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(g100_cycle, "G100Leg", leg)

    with pytest.raises(KeyboardInterrupt):
        world.run()

    assert len(world.alpaca.posted) == 4
    report = _only(world)
    assert (report.status, report.execution_interrupted) == (G100Status.INTERRUPTED, True)
    assert len(report.planned_client_order_ids) == 4


@pytest.mark.parametrize(
    ("approved_at", "closed"),
    [
        pytest.param(datetime(2025, 4, 1, 13, 24, 59, tzinfo=UTC), False, id="09:24:59-ET"),
        pytest.param(datetime(2025, 4, 1, 13, 25, 0, tzinfo=UTC), True, id="09:25:00-ET"),
    ],
)
def test_the_window_recheck_boundary_is_0925_et(
    world: G100World, approved_at: datetime, closed: bool
) -> None:
    world.gate = _LateAnswer(world.now, approved_at)

    if closed:
        with pytest.raises(G100RefusedError, match="window closed"):
            world.run()
        assert world.alpaca.posted == []
    else:
        assert world.run().status is G100Status.SUBMITTED


@pytest.mark.parametrize(
    ("at", "refused"),
    [
        pytest.param(datetime(2025, 4, 3, 12, 30, tzinfo=UTC), False, id="delay-3-not-late"),
        pytest.param(datetime(2025, 4, 4, 12, 30, tzinfo=UTC), True, id="delay-4-late"),
    ],
)
def test_the_late_boundary_is_more_than_3_weekdays(
    world: G100World, at: datetime, refused: bool
) -> None:
    if refused:
        with pytest.raises(G100RefusedError, match="rerun with --late"):
            world.run(at)
        assert world.alpaca.calls == []
    else:
        report = world.run(at)
        assert (report.delay_weekdays, report.late) == (3, False)


@pytest.mark.parametrize(
    ("equity", "refused"),
    [pytest.param(50_000.0, False, id="at-floor"), pytest.param(49_999.99, True, id="below-floor")],
)
def test_the_min_equity_boundary(world: G100World, equity: float, refused: bool) -> None:
    world.alpaca.equity = equity

    if refused:
        with pytest.raises(G100RefusedError, match="below MIN_EQUITY_USD"):
            world.run()
    else:
        assert world.run().status is G100Status.SUBMITTED


@pytest.mark.parametrize(
    ("spy_close", "refused"),
    [pytest.param(1000.0, False, id="exactly-1pp"), pytest.param(1000.01, True, id="past-1pp")],
)
def test_the_one_share_boundary_is_1pp_of_equity(
    world: G100World, spy_close: float, refused: bool
) -> None:
    closes = world.data.closes.copy()
    closes.loc[pd.Timestamp(MARCH_31), "SPY"] = spy_close
    world.data = EtfBars(world.data.opens, closes)

    if refused:
        with pytest.raises(G100RefusedError) as caught:
            world.run()
        assert caught.value.status is G100Status.PRICE_TOO_HIGH_FOR_FLOOR
    else:
        assert world.run().status is G100Status.SUBMITTED


# --- the intent file: a report written before the first order is sent ----------------------


def _intents(world: G100World) -> list[Path]:
    return sorted((world.root / "runs").glob("*.intent.json"))


def test_a_hard_kill_after_the_first_post_leaves_one_intent_with_every_planned_id(
    world: G100World,
) -> None:
    world.alpaca.kill_after_posts = 1

    with pytest.raises(HardKill):
        world.run()

    assert len(world.alpaca.posted) == 1
    assert len(_intents(world)) == 1
    [intent] = world.reports()
    assert (intent.status, intent.execution_interrupted) == (G100Status.INTERRUPTED, True)
    assert intent.planned_orders is not None
    assert len(intent.planned_client_order_ids) == 4
    assert intent.planned_client_order_ids == tuple(
        leg.request.client_order_id for leg in intent.orders
    )
    assert world.alpaca.posted[0] in intent.planned_client_order_ids


def test_a_hard_killed_run_still_uses_up_its_month(world: G100World) -> None:
    # Task 10's already-submitted check is not in yet: assert the rule it will read.
    world.alpaca.kill_after_posts = 1
    with pytest.raises(HardKill):
        world.run()

    reports = JsonG100ReportStore(world.root).load_all()

    assert [(r.as_of, counts_as_submitted(r)) for r in reports] == [(MARCH_31, True)]
    assert set(g100_submitted_orders(reports)) == set(reports[0].planned_client_order_ids)


def test_a_successful_run_leaves_no_intent_file(world: G100World) -> None:
    world.run()

    assert _intents(world) == []
    assert len(world.reports()) == 1


def test_a_run_that_crashed_with_an_exception_leaves_no_intent_file(world: G100World) -> None:
    world.alpaca.post_error = RuntimeError("socket died")

    with pytest.raises(RuntimeError):
        world.run()

    assert _intents(world) == []
    assert _only(world).status is G100Status.ERROR


def test_a_failing_intent_save_sends_nothing(world: G100World) -> None:
    world.intent_error = OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        world.run()

    assert world.alpaca.posted == []
    report = _only(world)
    assert (report.status, report.failed_stage) == (G100Status.ERROR, "execution")
    assert report.orders == ()


def test_a_dry_run_writes_no_intent(world: G100World) -> None:
    world.intent_error = OSError("must not be called")
    world.discard_error = OSError("must not be called")

    report = world.run(APRIL_MIDDAY, dry_run=True, any_time=True)

    assert report.status is G100Status.DRY_RUN
    assert _intents(world) == []


def test_a_failed_discard_does_not_fail_the_run_and_the_stale_intent_never_shadows(
    world: G100World,
) -> None:
    world.discard_error = OSError("read-only")

    report = world.run()

    assert report.status is G100Status.SUBMITTED
    assert len(_intents(world)) == 1
    assert world.reports() == (report,)


def test_a_failed_discard_after_a_crash_keeps_the_original_error(world: G100World) -> None:
    world.discard_error = OSError("read-only")
    world.alpaca.post_error = RuntimeError("socket died")

    with pytest.raises(RuntimeError, match="socket died"):
        world.run()

    assert _only(world).status is G100Status.ERROR


def test_a_crash_writes_an_error_report(world: G100World) -> None:
    world.fresh_error = DataProviderError("yfinance down")

    with pytest.raises(DataProviderError):
        world.run()

    report = _only(world)
    assert (report.status, report.failed_stage, report.error) == (
        G100Status.ERROR,
        "as_of",
        "DataProviderError: yfinance down",
    )


def test_an_unsaved_report_on_success_raises_a_report_save_error(world: G100World) -> None:
    deps = dataclasses.replace(world.deps(), reports=BrokenReportStore(), now=Clock(APRIL_MIDDAY))

    with pytest.raises(G100ReportSaveError) as caught:
        run_g100_cycle(deps, G100Options(dry_run=True, any_time=True))

    assert caught.value.report.status is G100Status.DRY_RUN
    assert isinstance(caught.value.__cause__, OSError)


def test_an_unsaved_report_on_failure_is_noted_on_the_original_error(world: G100World) -> None:
    deps = dataclasses.replace(world.deps(), reports=BrokenReportStore(), now=Clock(APRIL_MIDDAY))

    with pytest.raises(G100RefusedError) as caught:
        run_g100_cycle(deps, G100Options())

    assert caught.value.__notes__ == ["the G100 report could not be saved: OSError: disk full"]
