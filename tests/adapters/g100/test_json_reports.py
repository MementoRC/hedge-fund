"""JsonG100ReportStore: write-once atomic JSON per run, a faithful decoder, stock-store detection."""

from __future__ import annotations

import dataclasses
import json
import math
import os
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any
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
from hedge_fund.redaction import _secret_variants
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


def test_a_saved_report_masks_a_credential_echoed_in_a_failed_leg_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "pa'ss\"w\u00e9\\rd key"
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)
    forms = [secret, repr(secret), json.dumps(secret), ascii(secret), json.dumps(secret)[1:-1]]
    rejected = dataclasses.replace(
        leg("SPY", SubmitStatus.REJECTED), reason="bad " + " ; ".join(forms) + " end"
    )
    store = JsonG100ReportStore(tmp_path)

    store.save(report(orders=(rejected,)))

    [path] = (tmp_path / "runs").glob("*.json")
    text = path.read_text(encoding="utf-8")
    for form in forms:
        assert form not in text
        assert json.dumps(form)[1:-1] not in text
    [saved] = store.load_all()
    [saved_leg] = saved.orders
    assert saved_leg.reason is not None
    assert saved_leg.reason.startswith("bad <redacted>")
    assert saved_leg.reason.endswith(" end")


def test_r6_a_saved_report_masks_a_credential_in_the_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in [n for n in os.environ if n.startswith(("APCA_", "G100_APCA_"))]:
        monkeypatch.delenv(name)  # an inherited credential must not change the masked text
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "err-secret-value")
    store = JsonG100ReportStore(tmp_path)

    store.save(report(error="RuntimeError: rejected key err-secret-value"))

    [path] = (tmp_path / "runs").glob("*.json")
    assert "err-secret-value" not in path.read_text(encoding="utf-8")
    [loaded] = store.load_all()
    assert loaded.error == "RuntimeError: rejected key <redacted>"


def test_r6_json_escaping_does_not_rebuild_a_credential_in_the_saved_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "ab\\ncd-key"  # a literal backslash-n inside the credential
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)
    rebuilt = dataclasses.replace(
        leg("SPY", SubmitStatus.REJECTED),
        reason="bad ab\ncd-key end",  # a real newline
    )
    store = JsonG100ReportStore(tmp_path)

    store.save(report(orders=(rebuilt,)))

    [path] = (tmp_path / "runs").glob("*.json")
    text = path.read_text(encoding="utf-8")
    assert secret not in text
    assert json.dumps(secret)[1:-1] not in text


def test_r6_a_non_str_failed_leg_reason_is_a_validation_value_error(tmp_path: Path) -> None:
    bad = dataclasses.replace(leg("SPY", SubmitStatus.REJECTED), reason=123)  # type: ignore[arg-type]
    store = JsonG100ReportStore(tmp_path)

    with pytest.raises(ValueError, match=r"G100 report would not decode"):
        store.save(report(orders=(bad,)))


def test_r7_a_credential_inside_operational_fields_leaves_them_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "-buy-")  # inside every buy client order ID
    original = _full()
    store = JsonG100ReportStore(tmp_path)

    store.save(original)

    assert store.load_all() == (original,)


def test_r7_a_credential_that_is_a_json_escape_tail_does_not_break_the_saved_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "u00e9")
    original = report(error="RuntimeError: caf\u00e9")
    store = JsonG100ReportStore(tmp_path)

    store.save(original)

    [path] = (tmp_path / "runs").glob("*.json")
    text = path.read_text(encoding="utf-8")
    assert "u00e9" not in text
    assert json.loads(text)["error"] == "RuntimeError: caf\u00e9"
    assert store.load_all() == (original,)


def test_r7_a_credential_equal_to_a_required_key_keeps_every_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "client_order_id")
    original = _full()
    store = JsonG100ReportStore(tmp_path)

    store.save(original)

    [path] = (tmp_path / "runs").glob("*.json")
    assert '"client_order_id"' in path.read_text(encoding="utf-8")
    assert store.load_all() == (original,)


@pytest.mark.parametrize("reason", [date(2025, 3, 31), 1.5], ids=["date", "float"])
def test_r7_a_non_str_failed_leg_reason_is_refused_whatever_it_serializes_to(
    tmp_path: Path, reason: Any
) -> None:
    bad = dataclasses.replace(leg("SPY", SubmitStatus.REJECTED), reason=reason)
    store = JsonG100ReportStore(tmp_path)

    with pytest.raises(ValueError, match=r"G100 report would not decode"):
        store.save(report(orders=(bad,)))

    assert not (tmp_path / "runs").exists() or not list((tmp_path / "runs").glob("*.json"))


@pytest.mark.parametrize("saver", ["save", "save_intent"])
def test_r8_a_saved_report_masks_a_credential_in_the_tracking_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saver: str
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "tracking-secret-value")
    original = report(
        tracking_excluded=True,
        tracking=TrackingExcluded(
            "tracking unavailable: bad key tracking-secret-value", date(2025, 2, 28), 99_000.0
        ),
    )
    store = JsonG100ReportStore(tmp_path)

    getattr(store, saver)(original)

    [path] = (tmp_path / "runs").glob("*.json")
    assert "tracking-secret-value" not in path.read_text(encoding="utf-8")
    [loaded] = store.load_all()
    assert loaded == dataclasses.replace(
        original,
        tracking=TrackingExcluded(
            "tracking unavailable: bad key <redacted>", date(2025, 2, 28), 99_000.0
        ),
    )


def test_r15_a_load_error_never_quotes_a_credential_or_chains_to_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "s3cret-token")
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "2025-03-31_20250331T233000Z.json").write_text(
        json.dumps({"status": "s3cret-token"}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="unreadable G100 report") as caught:
        JsonG100ReportStore(tmp_path).load_all()

    assert "s3cret-token" not in str(caught.value)
    assert caught.value.__cause__ is None


def test_r15_a_save_error_never_quotes_a_credential_or_chains_to_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "s3cret-token")
    bad: Any = ("s3cret-token", 5)

    with pytest.raises(ValueError, match="would not decode") as caught:
        JsonG100ReportStore(tmp_path).save(report(planned_client_order_ids=bad))

    assert "s3cret-token" not in str(caught.value)
    assert caught.value.__cause__ is None


def test_r15_a_clean_load_error_keeps_its_cause(tmp_path: Path) -> None:
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "2025-03-31_20250331T233000Z.json").write_text(
        json.dumps({"status": "nope"}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="unreadable G100 report") as caught:
        JsonG100ReportStore(tmp_path).load_all()

    assert isinstance(caught.value.__cause__, ValueError)


def test_r8_a_credential_written_with_its_quote_marks_is_not_in_the_saved_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", '"quoted"')
    store = JsonG100ReportStore(tmp_path)

    store.save(report(error='key "quoted" refused'))

    [path] = (tmp_path / "runs").glob("*.json")
    assert '\\"quoted\\"' not in path.read_text(encoding="utf-8")
    assert '"quoted"' not in json.loads(path.read_text(encoding="utf-8"))["error"]


def test_r13_the_json_delimiters_are_not_part_of_the_credential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", '"quoted"')
    store = JsonG100ReportStore(tmp_path)

    store.save(report(error="quoted"))

    [path] = (tmp_path / "runs").glob("*.json")
    assert json.loads(path.read_text(encoding="utf-8"))["error"] == "quoted"


def test_r8_a_surrogate_escaped_credential_is_not_in_the_saved_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "caf\u00e9\udcffline\nend"
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)
    store = JsonG100ReportStore(tmp_path)

    store.save(report(error=f"rejected key {secret} twice"))

    [path] = (tmp_path / "runs").glob("*.json")
    text = path.read_text(encoding="utf-8")
    for variant in _secret_variants():
        assert variant not in text
    assert json.loads(text)["error"] == "rejected key <redacted> twice"


def test_r8_a_lone_surrogate_in_an_operational_field_does_not_lose_the_report(
    tmp_path: Path,
) -> None:
    odd = dataclasses.replace(leg("SPY", SubmitStatus.ACCEPTED), broker_order_id="ord-\ud800-1")
    store = JsonG100ReportStore(tmp_path)

    refusal: ValueError | None = None
    try:
        store.save(report(orders=(odd,)))
    except ValueError as exc:
        refusal = exc

    if refusal is None:
        [path] = (tmp_path / "runs").glob("*.json")
        json.loads(path.read_bytes().decode("utf-8"))
        return
    # refusing is allowed, but as the module's error and before anything is written
    assert type(refusal) is ValueError, type(refusal)
    assert "would not decode" in str(refusal)
    assert not (tmp_path / "runs").exists() or not list((tmp_path / "runs").iterdir())


def _nothing_written(root: Path) -> bool:
    return not (root / "runs").exists() or not list((root / "runs").iterdir())


def test_r9_an_id_whose_escaping_rebuilds_a_credential_is_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Rule pinned: save refuses (the module's ValueError, nothing written) rather than
    # let the surrogate escape recreate a configured value on disk.
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "ord-\\ud800")  # a literal backslash
    odd = dataclasses.replace(leg("SPY", SubmitStatus.ACCEPTED), broker_order_id="ord-\ud800")

    with pytest.raises(ValueError, match="would not decode") as caught:
        JsonG100ReportStore(tmp_path).save(report(orders=(odd,)))

    assert type(caught.value) is ValueError
    assert _nothing_written(tmp_path)


def test_r9_adjacent_lone_surrogates_are_refused_not_silently_combined(
    tmp_path: Path,
) -> None:
    # Rule pinned: an id that would not read back exactly (two lone surrogates the JSON
    # decoder fuses into one astral char) is refused with the module's ValueError, nothing written.
    pair = "\ud83d\ude00"
    odd = dataclasses.replace(leg("SPY", SubmitStatus.ACCEPTED), broker_order_id=f"ord-{pair}")
    store = JsonG100ReportStore(tmp_path)

    with pytest.raises(ValueError, match="would not decode") as caught:
        store.save(report(orders=(odd,)))

    assert type(caught.value) is ValueError
    assert _nothing_written(tmp_path)


def test_r9_a_lone_surrogate_id_is_saved_and_reads_back_exactly(tmp_path: Path) -> None:
    odd = dataclasses.replace(leg("SPY", SubmitStatus.ACCEPTED), broker_order_id="ord-\ud800-1")
    store = JsonG100ReportStore(tmp_path)

    store.save(report(orders=(odd,)))

    [path] = (tmp_path / "runs").glob("*.json")
    path.read_bytes().decode("utf-8")  # the file is valid UTF-8
    [loaded] = store.load_all()
    assert loaded.orders[0].broker_order_id == "ord-\ud800-1"


def test_r10_a_position_symbol_echoing_a_credential_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "g100-secret-r10")

    with pytest.raises(ValueError, match="would not decode") as caught:
        JsonG100ReportStore(tmp_path).save(report(holdings=(Holding("X-g100-secret-r10", 3),)))

    assert "g100-secret-r10" not in str(caught.value)
    assert _nothing_written(tmp_path)


def test_r10_a_veto_detail_echoing_a_credential_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "g100-secret-r10")
    vetoed = report(violations=(Violation("weight:X", 0.3, 0.2, "X-g100-secret-r10 too big"),))

    with pytest.raises(ValueError, match="would not decode"):
        JsonG100ReportStore(tmp_path).save(vetoed)

    assert _nothing_written(tmp_path)


def test_r10_an_escape_that_spells_a_credential_without_surrogates_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "ab\\ncd")  # a literal backslash and n
    odd = dataclasses.replace(leg("SPY", SubmitStatus.ACCEPTED), broker_order_id="ab\ncd")

    with pytest.raises(ValueError, match="would not decode"):
        JsonG100ReportStore(tmp_path).save(report(orders=(odd,)))

    assert _nothing_written(tmp_path)


def test_r10_a_field_name_equal_to_a_credential_is_not_a_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "client_order_id")
    odd = dataclasses.replace(leg("SPY", SubmitStatus.ACCEPTED), broker_order_id="ord-\ud800-1")
    store = JsonG100ReportStore(tmp_path)

    store.save(report(orders=(odd,)))

    [loaded] = store.load_all()
    assert loaded.orders[0].broker_order_id == "ord-\ud800-1"


def test_r11_a_raw_match_of_one_credential_does_not_hide_an_escape_built_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("G100_APCA_API_KEY_ID", "abcd-one")
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "ab\\ncd")  # a literal backslash and n
    odd = dataclasses.replace(leg("SPY", SubmitStatus.ACCEPTED), broker_order_id="abcd-one ab\ncd")

    with pytest.raises(ValueError, match="would not decode"):
        JsonG100ReportStore(tmp_path).save(report(orders=(odd,)))

    assert _nothing_written(tmp_path)


def test_r11_json_delimiters_alone_never_count_as_a_credential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", '"submitted"')
    store = JsonG100ReportStore(tmp_path)

    store.save(report(status=G100Status.SUBMITTED))

    [loaded] = store.load_all()
    assert loaded.status is G100Status.SUBMITTED


def test_r11_a_dynamic_key_whose_escape_spells_a_credential_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "ab\\ncd")  # a literal backslash and n
    full = _full()
    assert isinstance(full.tracking, G100Tracking)
    odd = dataclasses.replace(
        full, tracking=dataclasses.replace(full.tracking, slippage={"ab\ncd": 0.1})
    )

    with pytest.raises(ValueError, match="would not decode"):
        JsonG100ReportStore(tmp_path).save(odd)

    assert _nothing_written(tmp_path)


class _Opaque:
    def __repr__(self) -> str:
        return "OPAQUE-REPR-CONTENT"


class _BrokenRepr:
    def __repr__(self) -> str:
        raise RuntimeError("repr exploded")


def test_r8_the_validation_error_does_not_echo_a_non_str_diagnostic(tmp_path: Path) -> None:
    store = JsonG100ReportStore(tmp_path)

    with pytest.raises(ValueError, match=r"G100 report would not decode") as caught:
        store.save(report(error=_Opaque()))  # type: ignore[arg-type]

    assert "OPAQUE-REPR-CONTENT" not in str(caught.value)


@pytest.mark.parametrize("where", ["error", "reason"])
def test_r8_a_diagnostic_whose_repr_raises_is_the_module_value_error(
    tmp_path: Path, where: str
) -> None:
    store = JsonG100ReportStore(tmp_path)
    bad = _BrokenRepr()
    if where == "error":
        broken = report(error=bad)  # type: ignore[arg-type]
    else:
        failed = dataclasses.replace(leg("SPY", SubmitStatus.REJECTED), reason=bad)  # type: ignore[arg-type]
        broken = report(orders=(failed,))

    with pytest.raises(ValueError, match=r"G100 report would not decode"):
        store.save(broken)

    assert not (tmp_path / "runs").exists() or not list((tmp_path / "runs").glob("*.json"))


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


def test_reports_load_by_started_at_not_by_file_name(tmp_path: Path) -> None:
    store = JsonG100ReportStore(tmp_path)
    # The later as_of started first: its file name sorts last, started_at sorts it first.
    started_first = report(
        status=G100Status.ERROR,
        as_of=date(2025, 4, 30),
        started_at=datetime(2025, 3, 31, 23, 30, tzinfo=ZoneInfo("UTC")),
    )
    started_second = report(
        status=G100Status.SUBMITTED,
        as_of=date(2025, 3, 31),
        started_at=datetime(2025, 4, 30, 23, 30, tzinfo=ZoneInfo("UTC")),
    )
    store.save(started_second)
    store.save(started_first)

    assert store.load_all() == (started_first, started_second)


def test_non_finite_floats_round_trip(tmp_path: Path) -> None:
    store = JsonG100ReportStore(tmp_path)
    store.save(
        report(
            violations=(
                Violation("a", math.inf, -math.inf, "d"),
                Violation("b", -math.inf, math.inf, "d"),
            )
        )
    )

    (loaded,) = store.load_all()

    assert [(v.observed, v.limit) for v in loaded.violations] == [
        (math.inf, -math.inf),
        (-math.inf, math.inf),
    ]


def _stored_mutation(
    tmp_path: Path, mutate: Callable[[dict[str, Any]], None]
) -> JsonG100ReportStore:
    store = JsonG100ReportStore(tmp_path)
    store.save(_full())
    (path,) = (tmp_path / "runs").glob("*.json")
    body = json.loads(path.read_text(encoding="utf-8"))
    mutate(body)
    path.write_text(json.dumps(body), encoding="utf-8")
    return store


def _set(path: tuple[Any, ...], value: Any) -> Callable[[dict[str, Any]], None]:
    def mutate(body: dict[str, Any]) -> None:
        node: Any = body
        for step in path[:-1]:
            node = node[step]
        node[path[-1]] = value

    return mutate


def _drop(path: tuple[Any, ...]) -> Callable[[dict[str, Any]], None]:
    def mutate(body: dict[str, Any]) -> None:
        node: Any = body
        for step in path[:-1]:
            node = node[step]
        del node[path[-1]]

    return mutate


_ORDER = ("planned_orders", "orders", 0)
_LEG = ("orders", 0)
_LEG_ORDER = ("orders", 0, "request", "order")

_MALFORMED = {
    "float as str": _set(("pre_trade_equity",), "100000"),
    "nested float as str": _set(("tracking", "sim_nav"), "1.0"),
    "float key map as str": _set(("reference_prices", "SPY"), "500"),
    "float beyond range": _set(("reference_prices", "SPY"), 10**400),
    "int as str": _set(("holdings", 0, "shares"), "304"),
    "int as bool": _set(("holdings", 0, "shares"), True),
    "nested int as bool": _set((*_ORDER, "shares"), True),
    "optional int as bool": _set(("delay_weekdays",), True),
    "bool as int": _set(("late",), 1),
    "missing nested key": _drop((*_LEG, "request", "client_order_id")),
    "missing plan key": _drop((*_ORDER, "ref_price")),
    "missing top key": _drop(("tracking_excluded",)),
    "unknown status": _set(("status",), "bogus"),
    "unknown approval": _set(("approval",), "bogus"),
    "unknown leg status": _set((*_LEG, "status"), "bogus"),
    "unknown action": _set((*_LEG_ORDER, "action"), "bogus"),
    "offset-less datetime": _set(("started_at",), "2025-03-31T23:30:00"),
    "date as int": _set(("as_of",), 20250331),
    "client ids as a string": _set(("planned_client_order_ids",), "abc"),
    "client ids with a non-string": _set(("planned_client_order_ids",), ["a", 1]),
    "skipped as a list": _set(("planned_orders", "skipped"), ["ab"]),
    "skipped with a non-string value": _set(("planned_orders", "skipped"), {"SHY": 1}),
    "error as int": _set(("error",), 5),
    "failed_stage as int": _set(("failed_stage",), 5),
    "ticker as int": _set((*_LEG_ORDER, "ticker"), 5),
    "client_order_id as int": _set((*_LEG, "request", "client_order_id"), 5),
    "broker_order_id as int": _set((*_LEG, "broker_order_id"), 5),
    "reason as int": _set((*_LEG, "reason"), 5),
    "blocked as int": _set(("planned_orders", "blocked"), 5),
    "detail as int": _set(("violations", 0, "detail"), 5),
    "check as int": _set(("violations", 0, "check"), 5),
    "holding ticker as int": _set(("holdings", 0, "ticker"), 5),
    "tracking reason as int": _set(("tracking", "reason"), 5),
}


@pytest.mark.parametrize("mutate", _MALFORMED.values(), ids=_MALFORMED.keys())
def test_malformed_fields_raise_a_value_error_naming_the_file(
    tmp_path: Path, mutate: Callable[[dict[str, Any]], None]
) -> None:
    store = _stored_mutation(tmp_path, mutate)

    with pytest.raises(ValueError, match=r"\.json: unreadable G100 report"):
        store.load_all()


def test_extra_keys_are_ignored(tmp_path: Path) -> None:
    def add(body: dict[str, Any]) -> None:
        body["future_field"] = 1
        body["orders"][0]["future_field"] = 2
        body["tracking"]["future_field"] = 3

    store = _stored_mutation(tmp_path, add)

    assert store.load_all() == (_full(),)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
def test_an_unreadable_file_is_a_value_error_naming_it(tmp_path: Path) -> None:
    store = JsonG100ReportStore(tmp_path)
    store.save(report())
    (path,) = (tmp_path / "runs").glob("*.json")
    path.chmod(0)
    try:
        with pytest.raises(ValueError, match=r"\.json: unreadable G100 report: PermissionError"):
            store.load_all()
    finally:
        path.chmod(0o600)


def test_a_report_that_would_not_decode_is_refused_at_save(tmp_path: Path) -> None:
    naive = report(started_at=datetime(2025, 3, 31, 23, 30))

    with pytest.raises(ValueError, match="would not decode"):
        JsonG100ReportStore(tmp_path).save(naive)

    assert not (tmp_path / "runs").exists()


def _intent() -> G100Report:
    return report(status=G100Status.INTERRUPTED, execution_interrupted=True)


def test_an_intent_is_filed_beside_the_report_name_and_round_trips(tmp_path: Path) -> None:
    store = JsonG100ReportStore(tmp_path)

    store.save_intent(_intent())

    assert [path.name for path in (tmp_path / "runs").iterdir()] == [
        "2025-03-31_20250331T233000Z.intent.json"
    ]
    assert store.load_all() == (_intent(),)


def test_an_intent_with_its_final_report_yields_only_the_final_report(tmp_path: Path) -> None:
    store = JsonG100ReportStore(tmp_path)
    store.save_intent(_intent())
    store.save(report())

    assert store.load_all() == (report(),)


def test_discarding_an_intent_removes_it_and_is_idempotent(tmp_path: Path) -> None:
    store = JsonG100ReportStore(tmp_path)
    store.save_intent(_intent())

    store.discard_intent(_intent())
    store.discard_intent(_intent())

    assert list((tmp_path / "runs").iterdir()) == []


def test_discarding_an_intent_without_a_runs_directory_is_fine(tmp_path: Path) -> None:
    JsonG100ReportStore(tmp_path).discard_intent(_intent())


def test_a_malformed_intent_raises_naming_the_file(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "2025-03-31_20250331T233000Z.intent.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match=r"\.intent\.json: unreadable G100 report"):
        JsonG100ReportStore(tmp_path).load_all()


def test_an_intent_that_would_not_decode_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="would not decode"):
        JsonG100ReportStore(tmp_path).save_intent(report(started_at=datetime(2025, 3, 31, 23, 30)))

    assert not (tmp_path / "runs").exists()


def test_an_intent_is_write_once(tmp_path: Path) -> None:
    store = JsonG100ReportStore(tmp_path)
    store.save_intent(_intent())

    with pytest.raises(FileExistsError, match="intent"):
        store.save_intent(_intent())


def test_an_intent_is_refused_when_a_report_holds_the_same_name(tmp_path: Path) -> None:
    # two runs of one as_of in the same UTC second: the later final report could never be
    # saved and load_all would drop its intent, so nothing may be sent
    store = JsonG100ReportStore(tmp_path)
    store.save(report())

    with pytest.raises(FileExistsError, match="report"):
        store.save_intent(_intent())

    assert [path.name for path in (tmp_path / "runs").iterdir()] == [
        "2025-03-31_20250331T233000Z.json"
    ]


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
