"""Tracking inside a run: inception, exclusion and the full block (spec 4.4, 4.5)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from hedge_fund.domain.execution import SubmitStatus
from hedge_fund.domain.g100 import (
    EXCLUDED_INCEPTION,
    EXCLUDED_LATE,
    G100_TICKERS,
    TARGETS,
    G100Report,
    G100Status,
    G100Tracking,
    TrackingExcluded,
)
from hedge_fund.engine.allocation.backtest import simulate
from hedge_fund.engine.allocation.g100_tracking import G100_PAPER, nav_points
from hedge_fund.ports.data import DataProviderError
from hedge_fund.services import g100_cycle
from hedge_fund.services.g100_cycle import TRACKING_UNAVAILABLE, G100RefusedError
from tests.cycle_world import Clock
from tests.g100_world import APRIL_30, APRIL_EVENING, APRIL_FILL, MARCH_31, MARCH_EVENING, G100World


@pytest.fixture
def world(tmp_path: Path) -> G100World:
    return G100World(root=tmp_path, now=Clock(MARCH_EVENING))


def test_the_inception_run_is_excluded_with_its_as_of_and_equity(world: G100World) -> None:
    report = world.run()

    assert report.tracking == TrackingExcluded(EXCLUDED_INCEPTION, MARCH_31, 100_000.0)
    assert world.cached_days == []


def test_the_second_month_tracks_the_paper_book_against_the_simulation(world: G100World) -> None:
    march = world.run()
    opens = world.data.opens.loc[pd.Timestamp("2025-04-01")]
    spent = 0.0
    for leg in march.orders:
        order = leg.request.order
        world.alpaca.fill(leg.request.client_order_id, float(opens[order.ticker]), APRIL_FILL)
        world.alpaca.positions[order.ticker] = order.shares
        spent += order.shares * float(opens[order.ticker])
    closes = world.data.closes.loc[pd.Timestamp(APRIL_30)]
    invested = sum(world.alpaca.positions[t] * float(closes[t]) for t in G100_TICKERS)
    world.alpaca.equity = round(100_000.0 - spent + invested, 2)
    world.answer(False)

    april = world.run(APRIL_EVENING)

    tracking = april.tracking
    assert isinstance(tracking, G100Tracking)
    rows = slice(pd.Timestamp(MARCH_31), pd.Timestamp(APRIL_30))
    columns = list(G100_TICKERS)
    sim = simulate(
        world.data.opens.loc[rows, columns],
        world.data.closes.loc[rows, columns],
        G100_PAPER,
        start=MARCH_31,
    )
    expected_sim = sim.nav[-1].nav * 100_000.0
    assert (tracking.inception_as_of, tracking.inception_equity) == (MARCH_31, 100_000.0)
    assert tracking.sim_nav == pytest.approx(expected_sim)
    assert tracking.paper_nav == world.alpaca.equity
    assert tracking.tracking_diff == pytest.approx(world.alpaca.equity / expected_sim - 1)
    assert tracking.tracking_error is None  # two tracked points
    reference = world.data.closes.loc[pd.Timestamp(MARCH_31)]
    assert tracking.slippage == pytest.approx(
        {
            leg.request.client_order_id: float(opens[leg.request.order.ticker])
            / float(reference[leg.request.order.ticker])
            - 1
            for leg in march.orders
        }
    )
    assert tracking.residual_cash_weight == pytest.approx(
        (world.alpaca.equity - invested) / world.alpaca.equity
    )
    assert tracking.weight_drift == pytest.approx(
        {
            ticker: world.alpaca.positions[ticker] * float(closes[ticker]) / world.alpaca.equity
            - TARGETS[ticker]
            for ticker in G100_TICKERS
        }
    )
    assert world.cached_days == [APRIL_30 + timedelta(days=1)]  # the raw cache's clock


@pytest.mark.parametrize(
    "error", [DataProviderError("yfinance down"), ValueError("missing or non-positive price")]
)
def test_a_tracking_failure_never_aborts_the_run(world: G100World, error: Exception) -> None:
    march = world.run()
    world.fill_all(march)
    world.cached_error = error
    world.answer(True)

    april = world.run(APRIL_EVENING)

    assert april.tracking == TrackingExcluded(f"{TRACKING_UNAVAILABLE}: {error}", None, None)
    assert april.status is G100Status.SUBMITTED
    assert april.planned_orders is not None
    assert {leg.status for leg in april.orders} == {SubmitStatus.ACCEPTED}


@pytest.mark.parametrize("name", ["simulate", "track"])
def test_a_failure_inside_the_simulation_or_the_tracking_math_is_unavailable_not_fatal(
    world: G100World, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    march = world.run()
    world.fill_all(march)
    world.answer(True)

    def too_short(*args: object, **kwargs: object) -> object:
        raise ValueError("bars too short")

    monkeypatch.setattr(g100_cycle, name, too_short)

    april = world.run(APRIL_EVENING)

    assert april.tracking == TrackingExcluded(f"{TRACKING_UNAVAILABLE}: bars too short", None, None)
    assert april.status is G100Status.SUBMITTED
    assert {leg.status for leg in april.orders} == {SubmitStatus.ACCEPTED}


def test_a_dry_run_report_carries_the_tracking_block(world: G100World) -> None:
    march = world.run()
    world.fill_all(march)
    for leg in march.orders:
        world.alpaca.positions[leg.request.order.ticker] = leg.request.order.shares

    dry = world.run(APRIL_EVENING, dry_run=True)

    assert dry.status is G100Status.DRY_RUN
    assert isinstance(dry.tracking, G100Tracking)
    assert world.reports()[-1] == dry


def test_a_rerun_in_the_inception_month_is_excluded_as_inception(world: G100World) -> None:
    world.answer(False)
    assert world.run().status is G100Status.DECLINED  # nothing was sent: no inception yet
    world.answer(True)

    rerun = world.run(MARCH_EVENING + timedelta(minutes=5))

    assert rerun.status is G100Status.SUBMITTED
    assert rerun.tracking == TrackingExcluded(EXCLUDED_INCEPTION, MARCH_31, 100_000.0)
    assert world.cached_days == []


def test_a_tracking_excluded_run_is_left_out_and_cannot_set_inception(world: G100World) -> None:
    excluded = world.run(datetime(2025, 4, 2, 12, 30, tzinfo=UTC))  # 2 weekdays after Mar 31
    assert excluded.tracking == TrackingExcluded(EXCLUDED_LATE, None, None)
    world.fill_all(excluded)
    world.answer(False)

    april = world.run(APRIL_EVENING)

    assert april.tracking == TrackingExcluded(EXCLUDED_INCEPTION, APRIL_30, 100_000.0)
    assert MARCH_31 not in nav_points(world.reports())


def _fill_at_offsets(
    world: G100World, march: G100Report, legs: int | None = None
) -> dict[str, float]:
    """Fill the first ``legs`` March orders (all by default) at distinct offsets from ref price;
    the expected slippage per filled order id."""
    expected: dict[str, float] = {}
    for index, leg in enumerate(march.orders[:legs]):
        offset = 0.001 * (index + 1)
        ref = leg.request.order.ref_price
        cid = leg.request.client_order_id
        world.alpaca.fill(cid, ref * (1 + offset), APRIL_FILL)
        expected[cid] = offset
    return expected


def test_slippage_survives_a_dry_run_that_settled_the_fills_first(world: G100World) -> None:
    march = world.run()
    expected = _fill_at_offsets(world, march)
    world.run(APRIL_EVENING, dry_run=True)  # settles and saves March's fills
    world.answer(False)

    april = world.run(APRIL_EVENING + timedelta(minutes=5))

    tracking = april.tracking
    assert isinstance(tracking, G100Tracking)
    assert set(tracking.slippage) == {leg.request.client_order_id for leg in march.orders}
    assert tracking.slippage == pytest.approx(expected)
    assert tracking.mean_slippage == pytest.approx(sum(expected.values()) / len(expected))


def test_a_rerun_after_a_pending_refusal_reports_slippage_for_every_fill(
    world: G100World,
) -> None:
    march = world.run()
    expected = _fill_at_offsets(world, march, legs=len(march.orders) - 1)
    with pytest.raises(G100RefusedError, match="still pending"):
        world.run(APRIL_EVENING)  # settles all but the last, then refuses
    last = march.orders[-1].request
    world.alpaca.fill(last.client_order_id, last.order.ref_price * 1.5, APRIL_FILL)
    expected[last.client_order_id] = 0.5
    world.answer(False)

    april = world.run(APRIL_EVENING + timedelta(minutes=5))

    tracking = april.tracking
    assert isinstance(tracking, G100Tracking)
    assert tracking.slippage == pytest.approx(expected)
    assert len(tracking.slippage) == len(march.orders)


def test_inception_needs_an_accepted_or_duplicate_leg(world: G100World) -> None:
    world.alpaca.reject_sides = {"buy"}
    world.run()
    world.alpaca.reject_sides = set()
    world.answer(False)

    april = world.run(APRIL_EVENING)

    assert april.tracking == TrackingExcluded(EXCLUDED_INCEPTION, APRIL_30, 100_000.0)
