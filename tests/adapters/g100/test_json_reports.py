"""JsonG100ReportStore: write-once atomic JSON per run, a faithful decoder, stock-store detection."""

from __future__ import annotations

import json
import math
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from hedge_fund.adapters.g100 import JsonG100ReportStore
from hedge_fund.adapters.g100.json_reports import holds_stock_reports
from hedge_fund.domain.execution import SubmitStatus
from hedge_fund.domain.g100 import (
    SKIPPED_MIN_ORDER,
    G100Report,
    G100Status,
    G100Tracking,
    TrackingExcluded,
)
from hedge_fund.domain.orders import Holding, Order, OrderAction, OrderPlan
from hedge_fund.domain.risk import Violation
from hedge_fund.ports.g100_reports import G100ReportStore
from tests.g100_factories import AS_OF, leg, report


def _full() -> G100Report:
    plan = OrderPlan(
        as_of=AS_OF,
        orders=(Order("SPY", OrderAction.BUY, 50, 500.0, 25_000.0),),
        skipped={"SHY": SKIPPED_MIN_ORDER},
        residual_weight={"SPY": 0.0, "SHY": -0.0008},
        blocked=None,
    )
    return report(
        status=G100Status.INTERRUPTED,
        holdings=(Holding("SHY", 304),),
        reference_prices={"SPY": 500.0, "SHY": 82.0},
        planned_orders=plan,
        orders=(leg("SPY", SubmitStatus.ACCEPTED, shares=50, ref_price=500.0), leg("TLT", None)),
        planned_client_order_ids=("hf-2025-03-31-TLT-buy-10",),
        execution_interrupted=True,
        violations=(Violation("weight:SPY", 0.03, 0.02, "SPY post-trade weight 0.2800"),),
        tracking=G100Tracking(
            inception_as_of=date(2025, 2, 28),
            inception_equity=99_000.0,
            sim_nav=100_100.0,
            paper_nav=100_000.0,
            tracking_diff=-0.001,
            tracking_error=None,
            weight_drift={"SPY": 0.0},
            residual_cash_weight=0.001,
            slippage={"hf-2025-02-28-SPY-buy-50": 0.002},
            mean_slippage=0.002,
        ),
        failed_stage="execution",
        error="KeyboardInterrupt: ",
    )


def test_a_full_report_round_trips(tmp_path: Path) -> None:
    store: G100ReportStore = JsonG100ReportStore(tmp_path)

    store.save(_full())

    assert store.load_all() == (_full(),)


def test_the_flags_and_an_excluded_tracking_block_round_trip(tmp_path: Path) -> None:
    flagged = report(
        dry_run=True,
        late=True,
        tracking_excluded=True,
        delay_weekdays=3,
        tracking=TrackingExcluded("late run", date(2025, 2, 28), 99_000.0),
    )
    store = JsonG100ReportStore(tmp_path)

    store.save(flagged)

    (loaded,) = store.load_all()
    assert loaded == flagged
    assert loaded.dry_run is True
    assert loaded.late is True
    assert loaded.tracking_excluded is True


def test_a_tracking_block_with_a_mean_slippage_of_none_round_trips(tmp_path: Path) -> None:
    tracking = G100Tracking(
        inception_as_of=date(2025, 2, 28),
        inception_equity=99_000.0,
        sim_nav=1.0,
        paper_nav=1.0,
        tracking_diff=0.0,
        tracking_error=0.01,
        weight_drift={},
        residual_cash_weight=0.0,
        slippage={},
        mean_slippage=None,
    )
    store = JsonG100ReportStore(tmp_path)

    store.save(report(tracking=tracking))

    assert store.load_all()[0].tracking == tracking


def test_an_unresolved_excluded_report_round_trips_under_an_unresolved_name(tmp_path: Path) -> None:
    refused = report(
        status=G100Status.NO_TTY,
        as_of=None,
        delay_weekdays=None,
        pre_trade_equity=None,
        equity_observed_at=None,
        tracking=TrackingExcluded("no tracked history", None, None),
        failed_stage="tty",
        error="G100RefusedError: no interactive terminal",
    )
    store = JsonG100ReportStore(tmp_path)

    store.save(refused)

    assert [path.name for path in (tmp_path / "runs").iterdir()] == [
        "unresolved_20250331T233000Z.json"
    ]
    assert store.load_all() == (refused,)


def test_the_file_is_named_by_as_of_and_the_utc_start(tmp_path: Path) -> None:
    started = datetime(2025, 3, 31, 19, 30, 5, tzinfo=ZoneInfo("America/New_York"))

    JsonG100ReportStore(tmp_path).save(report(started_at=started))

    assert [path.name for path in (tmp_path / "runs").iterdir()] == [
        "2025-03-31_20250331T233005Z.json"
    ]


def test_reports_are_write_once(tmp_path: Path) -> None:
    store = JsonG100ReportStore(tmp_path)
    store.save(report())

    with pytest.raises(FileExistsError, match="started in this second exists"):
        store.save(report(status=G100Status.ERROR))

    assert [item.status for item in store.load_all()] == [G100Status.SUBMITTED]


def test_a_run_started_one_second_later_is_a_new_file(tmp_path: Path) -> None:
    store = JsonG100ReportStore(tmp_path)
    store.save(report())

    store.save(report(started_at=datetime(2025, 3, 31, 23, 30, 1, tzinfo=ZoneInfo("UTC"))))

    assert len(store.load_all()) == 2


def test_reports_load_in_start_order_and_nan_violations_decode(tmp_path: Path) -> None:
    store = JsonG100ReportStore(tmp_path)
    later = report(
        as_of=date(2025, 4, 30),
        started_at=datetime(2025, 4, 30, 23, 30, tzinfo=ZoneInfo("UTC")),
        violations=(Violation("ticker:QQQ", math.nan, math.nan, "QQQ is not a G100 ticker"),),
    )
    store.save(later)
    store.save(report())

    loaded = store.load_all()

    assert [item.as_of for item in loaded] == [AS_OF, date(2025, 4, 30)]
    assert math.isnan(loaded[1].violations[0].observed)


def test_a_malformed_report_raises_naming_the_file(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "bad.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="bad.json: unreadable G100 report"):
        JsonG100ReportStore(tmp_path).load_all()


@pytest.mark.parametrize(
    "content",
    [
        "",
        '{"status": "submitted"',  # truncated
        "not json",
        "[]",  # foreign: a list
        '"text"',  # foreign: a string
        "null",
        '{"outcome": "submitted"}',  # a stock report in the G100 store
    ],
)
def test_a_corrupt_truncated_or_foreign_file_is_a_value_error(tmp_path: Path, content: str) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "x.json").write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="x.json: unreadable G100 report"):
        JsonG100ReportStore(tmp_path).load_all()


def test_a_non_utf8_file_is_a_value_error(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "x.json").write_bytes(b"\xff\xfe\x00")

    with pytest.raises(ValueError, match="x.json: unreadable G100 report"):
        JsonG100ReportStore(tmp_path).load_all()


def test_a_non_json_file_in_runs_is_ignored(tmp_path: Path) -> None:
    store = JsonG100ReportStore(tmp_path)
    store.save(report())
    (tmp_path / "runs" / "notes.txt").write_text("not a report", encoding="utf-8")

    assert len(store.load_all()) == 1


def test_a_missing_runs_directory_loads_nothing(tmp_path: Path) -> None:
    assert JsonG100ReportStore(tmp_path).load_all() == ()


def test_stock_cycle_reports_are_detected(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    assert holds_stock_reports(tmp_path) is False  # no runs directory
    runs.mkdir()
    (runs / "garbage.json").write_text("not json", encoding="utf-8")
    JsonG100ReportStore(tmp_path).save(report())
    assert holds_stock_reports(tmp_path) is False
    (runs / "2026-01-02_220000.json").write_text(
        json.dumps({"outcome": "submitted"}), encoding="utf-8"
    )
    assert holds_stock_reports(tmp_path) is True


def test_stock_detection_ignores_non_objects_and_objects_without_outcome(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "a.json").write_text('["outcome"]', encoding="utf-8")
    (runs / "b.json").write_text('{"status": "submitted"}', encoding="utf-8")
    (runs / "c.json").write_bytes(b"\xff\xfe")

    assert holds_stock_reports(tmp_path) is False
