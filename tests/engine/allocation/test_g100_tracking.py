"""G100 tracking: inception, the NAV series, tracking error and the per-run block (spec 4.4)."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta

import pytest

from hedge_fund.domain.execution import SubmitStatus
from hedge_fund.domain.g100 import G100_TICKERS, G100Status
from hedge_fund.domain.ledger import Fill, FillStatus
from hedge_fund.domain.orders import Holding, OrderAction
from hedge_fund.domain.risk import NavPoint
from hedge_fund.engine.allocation.backtest import simulate
from hedge_fund.engine.allocation.g100_tracking import (
    G100_PAPER,
    NavPair,
    cash,
    inception,
    nav_points,
    slippage,
    track,
    tracking_error,
    weight_drift,
)
from tests.etf_bars import synthetic_bars
from tests.g100_factories import STARTED, leg, report

MONTH_ENDS = [
    date(2025, 1, 31),
    date(2025, 2, 28),
    date(2025, 3, 31),
    date(2025, 4, 30),
    date(2025, 5, 30),
    date(2025, 6, 30),
    date(2025, 7, 31),
    date(2025, 8, 29),
]
PRICES = {"SPY": 500.0, "TLT": 90.0, "GLD": 200.0, "SHY": 82.0}


def _pairs(months: list[date], log_ratios: list[float]) -> list[NavPair]:
    return [
        NavPair(day, 100.0 * math.exp(ratio), 100.0)
        for day, ratio in zip(months, log_ratios, strict=True)
    ]


def _fill(action: OrderAction, avg_price: float | None) -> Fill:
    filled = avg_price is not None
    return Fill(
        client_order_id="hf-2025-03-31-SPY-buy-10",
        broker_order_id="b-1",
        cycle_as_of=date(2025, 3, 31),
        ticker="SPY",
        action=action,
        requested_shares=10,
        filled_shares=10 if filled else 0,
        avg_price=avg_price,
        filled_at=datetime(2025, 4, 1, 13, 30, tzinfo=UTC) if filled else None,
        status=FillStatus.FILLED if filled else FillStatus.CANCELED,
        recorded_at=datetime(2025, 4, 1, 21, 0, tzinfo=UTC),
    )


def test_g100_paper_runs_through_simulate_on_four_columns() -> None:
    data = synthetic_bars(date(2024, 12, 2), date(2025, 4, 30))
    columns = list(G100_TICKERS)

    run = simulate(data.opens[columns], data.closes[columns], G100_PAPER, start=date(2025, 1, 31))

    assert run.name == "G100-PAPER"
    assert run.nav[0] == NavPoint(date(2025, 1, 31), 1.0)
    assert [trade.day for trade in run.trades] == [
        date(2025, 2, 3),
        date(2025, 3, 3),
        date(2025, 4, 1),
    ]
    with pytest.raises(ValueError, match="weights must be 5"):
        simulate(data.opens, data.closes, G100_PAPER, start=date(2025, 1, 31))


def test_inception_is_the_first_counted_report_with_an_acknowledged_leg() -> None:
    acked = (leg("SPY", SubmitStatus.ACCEPTED),)
    hour = timedelta(hours=1)
    reports = [
        report(as_of=date(2025, 1, 31), started_at=STARTED, status=G100Status.DECLINED),
        report(
            as_of=date(2025, 2, 28),
            started_at=STARTED + hour,
            orders=(leg("SPY", SubmitStatus.REJECTED),),
        ),
        report(
            as_of=date(2025, 2, 28),
            started_at=STARTED + 2 * hour,
            tracking_excluded=True,
            orders=acked,
        ),
        report(as_of=date(2025, 2, 28), started_at=STARTED + 3 * hour, dry_run=True, orders=acked),
        report(
            as_of=date(2025, 3, 31),
            started_at=STARTED + 4 * hour,
            orders=(leg("SPY", SubmitStatus.DUPLICATE),),
            pre_trade_equity=101_000.0,
        ),
        report(as_of=date(2025, 4, 30), started_at=STARTED + 5 * hour, orders=acked),
    ]

    assert inception(reversed(reports)) == (date(2025, 3, 31), 101_000.0)
    assert inception([]) is None


def test_the_paper_nav_is_the_latest_counted_report_per_as_of() -> None:
    feb, mar, apr = date(2025, 2, 28), date(2025, 3, 31), date(2025, 4, 30)
    hour = timedelta(hours=1)
    reports = [
        report(as_of=feb, started_at=STARTED, pre_trade_equity=99_000.0),
        report(
            as_of=mar,
            started_at=STARTED + hour,
            status=G100Status.DECLINED,
            pre_trade_equity=100_000.0,
        ),
        report(
            as_of=mar,
            started_at=STARTED + 2 * hour,
            status=G100Status.NO_TRADES,
            pre_trade_equity=100_500.0,
        ),
        report(
            as_of=mar,
            started_at=STARTED + 3 * hour,
            status=G100Status.VETOED,
            pre_trade_equity=1.0,
        ),
        report(as_of=mar, started_at=STARTED + 4 * hour, dry_run=True, pre_trade_equity=2.0),
        report(
            as_of=apr, started_at=STARTED + 5 * hour, tracking_excluded=True, pre_trade_equity=3.0
        ),
    ]

    assert nav_points(reversed(reports)) == {feb: 99_000.0, mar: 100_500.0}


def test_tracking_error_is_annualised_over_consecutive_months() -> None:
    # changes .01 .02 -.01 .02 .01: sample std sqrt(.00015), times sqrt(12)
    pairs = _pairs(MONTH_ENDS[:6], [0.0, 0.01, 0.03, 0.02, 0.04, 0.05])

    assert tracking_error(pairs) == pytest.approx(math.sqrt(0.00015) * math.sqrt(12))


def test_tracking_error_is_null_below_six_points() -> None:
    assert tracking_error(_pairs(MONTH_ENDS[:5], [0.0, 0.01, 0.03, 0.02, 0.04])) is None


def test_a_gap_breaks_the_pair_and_is_skipped_not_interpolated() -> None:
    months = [day for day in MONTH_ENDS if day.month != 4]  # April missing or excluded
    pairs = _pairs(months, [0.0, 0.01, 0.02, 0.10, 0.11, 0.12, 0.13])

    assert tracking_error(pairs) == pytest.approx(0.0, abs=1e-12)  # Mar->May is not a change


def test_tracking_error_is_null_without_two_consecutive_changes() -> None:
    months = [
        MONTH_ENDS[0],
        MONTH_ENDS[2],
        MONTH_ENDS[4],
        MONTH_ENDS[6],
        date(2025, 10, 31),
        date(2025, 12, 31),
    ]

    assert tracking_error(_pairs(months, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])) is None


def test_tracking_error_needs_exactly_two_changes_not_one() -> None:
    sparse = [date(2025, 6, 30), date(2025, 8, 29), date(2025, 10, 31)]
    two = [MONTH_ENDS[0], MONTH_ENDS[1], MONTH_ENDS[2], *sparse]  # Jan-Feb, Feb-Mar
    one = [
        MONTH_ENDS[0],
        MONTH_ENDS[1],
        date(2025, 4, 30),
        date(2025, 6, 30),
        sparse[1],
        date(2025, 12, 31),
    ]

    assert tracking_error(_pairs(two, [0.0, 0.01, 0.03, 0.0, 0.0, 0.0])) == pytest.approx(
        math.sqrt(0.00005) * math.sqrt(12)
    )
    assert tracking_error(_pairs(one, [0.0, 0.01, 0.0, 0.0, 0.0, 0.0])) is None


def test_buy_to_cover_slips_like_a_buy() -> None:
    assert slippage(_fill(OrderAction.BUY_TO_COVER, 100.5), 100.0) == pytest.approx(0.005)


def test_an_identical_series_tracks_at_zero() -> None:
    sim = {day: 1.0 + 0.01 * i for i, day in enumerate(MONTH_ENDS[:6])}
    paper = {day: nav * 100_000.0 for day, nav in sim.items()}
    as_of = MONTH_ENDS[5]

    block = track(
        inception_as_of=MONTH_ENDS[0],
        inception_equity=100_000.0,
        as_of=as_of,
        equity=paper[as_of],
        sim=sim,
        paper=paper,
        holdings=(),
        prices=PRICES,
        slippages={},
    )

    assert block.sim_nav == pytest.approx(paper[as_of])
    assert block.paper_nav == paper[as_of]
    assert block.tracking_diff == pytest.approx(0.0, abs=1e-12)
    assert block.tracking_error == pytest.approx(0.0, abs=1e-12)
    assert block.mean_slippage is None


def test_a_constant_gap_shows_in_the_difference_not_the_error() -> None:
    sim = {day: 1.0 + 0.01 * i for i, day in enumerate(MONTH_ENDS[:6])}
    paper = {day: nav * 100_000.0 * 0.99 for day, nav in sim.items()}
    as_of = MONTH_ENDS[5]

    block = track(
        inception_as_of=MONTH_ENDS[0],
        inception_equity=100_000.0,
        as_of=as_of,
        equity=paper[as_of],
        sim=sim,
        paper=paper,
        holdings=(),
        prices=PRICES,
        slippages={"a": 0.002, "b": 0.004},
    )

    assert block.tracking_diff == pytest.approx(-0.01)
    assert block.tracking_error == pytest.approx(0.0, abs=1e-12)
    assert block.slippage == {"a": 0.002, "b": 0.004}
    assert block.mean_slippage == pytest.approx(0.003)


def test_track_needs_a_simulated_point_on_as_of() -> None:
    with pytest.raises(ValueError, match="no point on 2025-02-28"):
        track(
            inception_as_of=MONTH_ENDS[0],
            inception_equity=100_000.0,
            as_of=MONTH_ENDS[1],
            equity=100_000.0,
            sim={MONTH_ENDS[0]: 1.0},
            paper={},
            holdings=(),
            prices=PRICES,
            slippages={},
        )


def test_weight_drift_and_residual_cash_are_measured_pre_trade() -> None:
    holdings = (Holding("SPY", 50), Holding("TLT", 300), Holding("GLD", 100))  # 72_000 invested

    assert weight_drift(holdings, PRICES, 100_000.0) == pytest.approx(
        {"SPY": 0.0, "TLT": 0.02, "GLD": -0.05, "SHY": -0.25}
    )
    assert cash(holdings, PRICES, 100_000.0) == pytest.approx(28_000.0)


@pytest.mark.parametrize(
    ("action", "avg_price"),
    [(OrderAction.BUY, 100.5), (OrderAction.SELL, 99.5)],
)
def test_slippage_is_signed_by_side(action: OrderAction, avg_price: float) -> None:
    assert slippage(_fill(action, avg_price), 100.0) == pytest.approx(0.005)


def _track_with(*, equity: float, inception_equity: float, sim_value: float = 1.0) -> object:
    as_of = MONTH_ENDS[1]
    return track(
        inception_as_of=MONTH_ENDS[0],
        inception_equity=inception_equity,
        as_of=as_of,
        equity=equity,
        sim={MONTH_ENDS[0]: 1.0, as_of: sim_value},
        paper={},
        holdings=(),
        prices=PRICES,
        slippages={},
    )


@pytest.mark.parametrize(
    ("equity", "inception_equity", "sim_value"),
    [
        (0.0, 100_000.0, 1.0),
        (-1.0, 100_000.0, 1.0),
        (math.nan, 100_000.0, 1.0),
        (math.inf, 100_000.0, 1.0),
        (100_000.0, 0.0, 1.0),
        (100_000.0, 100_000.0, 0.0),
        (100_000.0, 100_000.0, -0.5),
        (100_000.0, 100_000.0, math.nan),
        (100_000.0, math.inf, 1.0),
    ],
)
def test_a_degenerate_denominator_is_a_value_error_not_a_zero_division(
    equity: float, inception_equity: float, sim_value: float
) -> None:
    with pytest.raises(ValueError, match="positive and finite"):
        _track_with(equity=equity, inception_equity=inception_equity, sim_value=sim_value)


def test_a_degenerate_paper_or_simulated_point_in_the_series_is_a_value_error() -> None:
    sim = {day: 1.0 + 0.01 * i for i, day in enumerate(MONTH_ENDS[:6])}
    paper = {day: nav * 100_000.0 for day, nav in sim.items()}
    paper[MONTH_ENDS[2]] = 0.0

    with pytest.raises(ValueError, match="positive and finite"):
        track(
            inception_as_of=MONTH_ENDS[0],
            inception_equity=100_000.0,
            as_of=MONTH_ENDS[5],
            equity=paper[MONTH_ENDS[5]],
            sim=sim,
            paper=paper,
            holdings=(),
            prices=PRICES,
            slippages={},
        )
    with pytest.raises(ValueError, match="positive and finite"):
        tracking_error([NavPair(day, 100.0, 0.0) for day in MONTH_ENDS[:6]])


def test_december_to_january_is_a_consecutive_change() -> None:
    months = [
        date(2024, 8, 30),
        date(2024, 9, 30),
        date(2024, 10, 31),
        date(2024, 11, 29),
        date(2024, 12, 31),
        date(2025, 1, 31),
    ]

    # the same changes as the first test; the last one is Dec -> Jan
    got = tracking_error(_pairs(months, [0.0, 0.01, 0.03, 0.02, 0.04, 0.05]))

    assert got == pytest.approx(math.sqrt(0.00015) * math.sqrt(12))


def test_a_paper_point_without_a_simulated_date_is_dropped() -> None:
    sim = {day: 1.0 + 0.01 * i for i, day in enumerate(MONTH_ENDS[:6])}
    paper = {day: nav * 100_000.0 * 0.99 for day, nav in sim.items()}
    paper[date(2025, 9, 30)] = 1.0  # no simulated value on this date
    as_of = MONTH_ENDS[5]

    block = track(
        inception_as_of=MONTH_ENDS[0],
        inception_equity=100_000.0,
        as_of=as_of,
        equity=paper[as_of],
        sim=sim,
        paper=paper,
        holdings=(),
        prices=PRICES,
        slippages={},
    )

    assert block.tracking_error == pytest.approx(0.0, abs=1e-12)


def test_tracking_error_does_not_depend_on_input_order() -> None:
    pairs = _pairs(MONTH_ENDS[:6], [0.0, 0.01, 0.03, 0.02, 0.04, 0.05])
    shuffled = [pairs[i] for i in (3, 0, 5, 2, 4, 1)]

    assert tracking_error(shuffled) == pytest.approx(math.sqrt(0.00015) * math.sqrt(12))


def test_reports_without_as_of_or_equity_are_skipped() -> None:
    acked = (leg("SPY", SubmitStatus.ACCEPTED),)
    hour = timedelta(hours=1)
    reports = [
        report(started_at=STARTED, as_of=None, orders=acked),
        report(started_at=STARTED + hour, pre_trade_equity=None, orders=acked),
        report(
            started_at=STARTED + 2 * hour,
            as_of=date(2025, 4, 30),
            pre_trade_equity=98_000.0,
            orders=acked,
        ),
        report(started_at=STARTED + 3 * hour, as_of=None, pre_trade_equity=5.0),
        report(started_at=STARTED + 4 * hour, as_of=date(2025, 5, 30), pre_trade_equity=None),
    ]

    assert inception(reports) == (date(2025, 4, 30), 98_000.0)
    assert nav_points(reports) == {date(2025, 4, 30): 98_000.0}


@pytest.mark.parametrize("function", [weight_drift, cash])
@pytest.mark.parametrize("bad", [None, 0.0, -1.0, math.nan, math.inf])
def test_every_g100_ticker_needs_a_usable_price(function, bad: float | None) -> None:  # type: ignore[no-untyped-def]
    prices = {**PRICES, "GLD": bad}
    if bad is None:
        del prices["GLD"]

    with pytest.raises(ValueError, match=r"no usable price for GLD"):
        function((Holding("SPY", 1),), prices, 100_000.0)


@pytest.mark.parametrize("function", [weight_drift, cash])
@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_weight_drift_and_cash_need_a_usable_equity(function, bad: float) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="equity must be positive and finite"):
        function((), PRICES, bad)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_slippage_needs_a_usable_reference_price(bad: float) -> None:
    with pytest.raises(ValueError, match="reference price must be positive and finite"):
        slippage(_fill(OrderAction.BUY, 100.5), bad)


def test_duplicate_holdings_are_summed_in_drift_and_cash() -> None:
    split = (Holding("SPY", 20), Holding("SPY", 30), Holding("TLT", 300))
    whole = (Holding("SPY", 50), Holding("TLT", 300))

    assert weight_drift(split, PRICES, 100_000.0) == pytest.approx(
        weight_drift(whole, PRICES, 100_000.0)
    )
    assert weight_drift(split, PRICES, 100_000.0)["SPY"] == pytest.approx(0.0)
    assert cash(split, PRICES, 100_000.0) == pytest.approx(cash(whole, PRICES, 100_000.0))


def test_duplicate_as_of_dates_are_not_a_change() -> None:
    pairs = _pairs(MONTH_ENDS[:5], [0.0, 0.01, 0.03, 0.02, 0.04])
    pairs.append(pairs[-1])

    assert tracking_error(pairs) == pytest.approx(math.sqrt(0.0002) * math.sqrt(12))


def test_a_zero_fill_has_no_slippage() -> None:
    with pytest.raises(ValueError, match="no slippage"):
        slippage(_fill(OrderAction.BUY, None), 100.0)
