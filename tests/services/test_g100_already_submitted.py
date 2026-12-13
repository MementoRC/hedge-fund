"""Step 5: a month already used is refused before any broker call (spec 3.2, 5)."""

from __future__ import annotations

import math
import re
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from hedge_fund.domain.g100 import G100_TICKERS, G100Status
from hedge_fund.engine.allocation.g100_tracking import nav_points
from hedge_fund.ports.etf_prices import EtfBars
from hedge_fund.services.g100_cycle import G100RefusedError
from tests.cycle_world import Clock
from tests.g100_world import (
    APRIL_30,
    APRIL_EVENING,
    APRIL_MORNING,
    MARCH_31,
    MARCH_EVENING,
    G100World,
    HardKill,
)

LATER = MARCH_EVENING + timedelta(minutes=5)


@pytest.fixture
def world(tmp_path: Path) -> G100World:
    return G100World(root=tmp_path, now=Clock(MARCH_EVENING))


def _refused_again(world: G100World) -> None:
    world.alpaca.calls.clear()
    world.alpaca.looked_up.clear()
    world.answer(True)
    with pytest.raises(G100RefusedError, match="already submitted") as refused:
        world.run(LATER)
    assert "the next run's settle reconciles it" in str(refused.value)
    assert world.alpaca.calls == []
    assert world.alpaca.looked_up == []  # the unfilled orders are not even looked up
    assert world.reports()[-1].failed_stage == "already_submitted"


def test_a_submitted_report_of_an_earlier_month_does_not_block_this_month(
    world: G100World,
) -> None:
    march = world.run()
    world.fill_all(march)
    world.answer(True)

    april = world.run(APRIL_EVENING)

    assert (march.as_of, april.as_of) == (MARCH_31, APRIL_30)
    assert april.status is G100Status.SUBMITTED


def test_a_submitted_report_blocks_a_later_as_of_of_the_same_month(world: G100World) -> None:
    full = world.data
    day = pd.Timestamp(MARCH_31)
    world.data = EtfBars(full.opens.drop(day), full.closes.drop(day))
    early = world.run(APRIL_MORNING)  # the month-end bar is not there yet: as_of is March 28
    assert early.as_of == date(2025, 3, 28)
    world.data = full  # the 31st bar appears
    world.answer(True)

    with pytest.raises(G100RefusedError, match="already submitted"):
        world.run(APRIL_MORNING + timedelta(minutes=5))

    assert world.reports()[-1].failed_stage == "already_submitted"


@pytest.mark.parametrize(
    ("name", "body"),
    [
        pytest.param("2025-03-28_20250328T233000Z.json", "{not json", id="corrupt-report"),
        pytest.param("2025-03-28_20250328T233000Z.json", "{}", id="report-missing-fields"),
        pytest.param("2025-03-28_20250328T233000Z.intent.json", "[1", id="corrupt-intent"),
        pytest.param("2025-03-28_20250328T233000Z.json", None, id="unreadable-report"),
    ],
)
def test_an_unreadable_prior_report_or_intent_stops_the_run_before_any_broker_call(
    world: G100World, name: str, body: str | None
) -> None:
    runs = world.root / "runs"
    runs.mkdir(parents=True)
    if body is None:
        (runs / name).mkdir()  # reading a directory raises IsADirectoryError
    else:
        (runs / name).write_text(body, encoding="utf-8")

    with pytest.raises(ValueError, match=re.escape(f"{name}: unreadable G100 report")):
        world.run()

    assert world.alpaca.calls == []
    assert world.alpaca.posted == []
    assert world.gate.summaries == []


def test_a_submitted_month_is_refused_before_any_broker_call(world: G100World) -> None:
    world.run()

    _refused_again(world)


def test_an_all_rejected_month_counts_as_submitted(world: G100World) -> None:
    world.alpaca.reject_sides = {"buy"}
    world.run()
    world.alpaca.reject_sides = set()

    _refused_again(world)


def test_a_no_trades_month_counts_and_is_a_nav_point(world: G100World) -> None:
    closes = world.data.closes.loc[pd.Timestamp(MARCH_31)]
    world.alpaca.positions = {t: math.floor(25_000.0 / closes[t]) for t in G100_TICKERS}
    assert world.run().status is G100Status.NO_TRADES

    _refused_again(world)
    assert nav_points(world.reports()) == {MARCH_31: 100_000.0}


@pytest.mark.parametrize("raised", [KeyboardInterrupt(), RuntimeError("socket died")])
def test_an_error_or_interrupted_run_with_a_sent_order_counts(
    world: G100World, raised: BaseException
) -> None:
    world.alpaca.post_error = raised
    with pytest.raises(type(raised)):
        world.run()
    world.alpaca.post_error = None

    _refused_again(world)


def test_a_hard_killed_run_leaves_an_intent_that_refuses_the_next_run(world: G100World) -> None:
    world.alpaca.kill_after_posts = 1
    with pytest.raises(HardKill):
        world.run()
    assert [r.status for r in world.reports()] == [G100Status.INTERRUPTED]
    posted = len(world.alpaca.posted)
    world.alpaca.killed = False  # a new process
    world.alpaca.kill_after_posts = None

    with pytest.raises(G100RefusedError, match="already submitted") as refused:
        world.run(LATER)

    assert refused.value.status is G100Status.ERROR
    assert len(world.alpaca.posted) == posted
    assert world.reports()[-1].failed_stage == "already_submitted"


def test_declined_vetoed_dry_run_and_unsent_errors_do_not_count(world: G100World) -> None:
    world.answer(False)
    assert world.run().status is G100Status.DECLINED
    world.alpaca.positions = {"QQQ": 5}
    assert world.run(MARCH_EVENING + timedelta(minutes=1)).status is G100Status.VETOED
    world.alpaca.positions = {}
    assert (
        world.run(MARCH_EVENING + timedelta(minutes=2), dry_run=True).status is G100Status.DRY_RUN
    )
    world.alpaca.equity = 40_000.0
    with pytest.raises(G100RefusedError, match="below MIN_EQUITY_USD"):
        world.run(MARCH_EVENING + timedelta(minutes=3))
    world.alpaca.equity = 100_000.0
    world.answer(True)

    assert world.run(LATER).status is G100Status.SUBMITTED
