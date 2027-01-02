"""``hedge-fund g100-cycle``: wiring, the key and root refusals, the summary and the exit codes."""

from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Callable
from datetime import date
from pathlib import Path

import click
import pytest
from typer.testing import CliRunner, Result

from hedge_fund import cli
from hedge_fund.adapters.account import JsonSnapshotStore
from hedge_fund.adapters.account.file_lock import FileCycleLock
from hedge_fund.adapters.approval import ConsoleApprovalGate
from hedge_fund.adapters.approval.console import stdin_is_interactive
from hedge_fund.adapters.broker import AlpacaPaperBroker
from hedge_fund.adapters.data.etf_cache import CachingEtfBars
from hedge_fund.adapters.data.yfinance_etf import YFinanceEtfBars
from hedge_fund.adapters.g100 import JsonG100ReportStore
from hedge_fund.adapters.ledger import JsonFillStore
from hedge_fund.domain.execution import SubmitStatus
from hedge_fund.domain.g100 import G100Leg, G100Report, G100Status, TrackingExcluded
from hedge_fund.domain.orders import OrderAction
from hedge_fund.domain.risk import Violation
from hedge_fund.ports.data import DataProviderError
from hedge_fund.ports.g100_reports import G100ReportStore
from hedge_fund.redaction import one_line, redacted
from hedge_fund.services.g100_cycle import G100Keys, G100RefusedError
from tests.cycle_world import Clock
from tests.g100_factories import leg as g100_leg
from tests.g100_factories import report as g100_report
from tests.g100_world import (
    APRIL_EVENING,
    APRIL_MIDDAY,
    MARCH_EVENING,
    BrokenReportStore,
    G100World,
)

runner = CliRunner()


class _SaveFails:
    """A report store whose final ``save`` fails; the intent calls pass through."""

    def __init__(self, inner: G100ReportStore) -> None:
        self._inner = inner

    def save(self, report: G100Report) -> None:
        raise OSError("disk full")

    def save_intent(self, report: G100Report) -> None:
        self._inner.save_intent(report)

    def discard_intent(self, report: G100Report) -> None:
        self._inner.discard_intent(report)

    def load_all(self) -> tuple[G100Report, ...]:
        return self._inner.load_all()


def _legs(text: str) -> dict[str, str]:
    """client_order_id -> "<status>[: <reason>]" for every leg line of a summary."""
    pairs = (line.strip().split(": ", 1) for line in text.splitlines() if line.startswith("  hf-"))
    return dict(pairs)


def _invoke(*args: str) -> Result:
    return runner.invoke(cli.app, ["g100-cycle", *args])


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> G100World:
    world = G100World(root=tmp_path / "g100", now=Clock(MARCH_EVENING))
    monkeypatch.setattr(cli, "build_g100_deps", lambda root: world.deps())
    return world


def _at(world: G100World, *args: str) -> Result:
    return _invoke(*args, "--root", str(world.root))


# --- the command and its exit codes ------------------------------------------------------


def test_g100_cycle_is_a_named_subcommand() -> None:
    assert "g100-cycle" in runner.invoke(cli.app, ["--help"]).output
    help_text = click.unstyle(_invoke("--help").output)
    for flag in ("--as-of", "--dry-run", "--any-time", "--late", "--root"):
        assert flag in help_text


def test_a_dry_run_prints_the_plan_and_exits_0(world: G100World) -> None:
    world.now = Clock(APRIL_MIDDAY)

    result = _at(world, "--dry-run", "--any-time")

    assert result.exit_code == 0
    assert "status: dry-run" in result.output
    assert "G100 rebalance for as_of 2025-03-31" in result.output
    assert "tracking: excluded" in result.output
    assert f"reports: {world.root / 'runs'}" in result.output


def test_a_submitted_run_lists_every_leg_and_exits_0(world: G100World) -> None:
    result = _at(world)

    assert result.exit_code == 0
    assert "status: submitted" in result.output
    assert result.output.count(": accepted") == 4


def test_rejected_legs_exit_3_with_their_reason_and_a_stderr_line(world: G100World) -> None:
    world.alpaca.reject_sides = {"buy"}

    result = _at(world)

    assert result.exit_code == 3
    assert "status: submitted" in result.output
    assert len(world.alpaca.posted) == 4
    expected = dict.fromkeys(world.alpaca.posted, "rejected: insufficient buying power")
    assert _legs(result.output) == expected
    assert "g100: 4 order(s) failed; see report" in result.stderr


def test_some_accepted_and_one_rejected_leg_exits_3_and_counts_only_the_failed(
    world: G100World,
) -> None:
    world.alpaca.reject_tickers = {"GLD"}

    result = _at(world)

    assert result.exit_code == 3
    assert len(world.alpaca.posted) == 4
    assert _legs(result.output) == {
        cid: "rejected: insufficient buying power" if "-GLD-" in cid else "accepted"
        for cid in world.alpaca.posted
    }
    assert "g100: 1 order(s) failed; see report" in result.stderr
    [persisted] = world.reports()
    assert persisted.status is G100Status.SUBMITTED


def test_a_rejected_sell_with_skipped_buys_counts_one_failed_leg(
    world: G100World, monkeypatch: pytest.MonkeyPatch, keys: dict[str, str]
) -> None:
    orders = (
        dataclasses.replace(
            g100_leg("QQQ", SubmitStatus.REJECTED, action=OrderAction.SELL), reason="no shares"
        ),
        dataclasses.replace(
            g100_leg("SPY", SubmitStatus.SKIPPED),
            reason=f"sell failed\nkey {keys['G100_APCA_API_KEY_ID']}",
        ),
        dataclasses.replace(
            g100_leg("TLT", SubmitStatus.SKIPPED), reason="skipped: the sell leg was rejected"
        ),
    )
    monkeypatch.setattr(cli, "run_g100_cycle", lambda deps, options: g100_report(orders=orders))

    result = _at(world)

    assert result.exit_code == 3
    assert keys["G100_APCA_API_KEY_ID"] not in result.output
    assert _legs(result.output) == {
        orders[0].request.client_order_id: "rejected: no shares",
        orders[1].request.client_order_id: "skipped",
        orders[2].request.client_order_id: "skipped",
    }
    assert "g100: 1 order(s) failed; see report" in result.stderr


def test_a_failed_leg_reason_is_redacted_and_kept_on_one_line(
    world: G100World, keys: dict[str, str]
) -> None:
    _broker_holds_the_env_keys(world, keys)
    world.alpaca.reject_sides = {"buy"}
    world.alpaca.reject_message = f"bad {keys['G100_APCA_API_KEY_ID']}\nsecond\tline\x1b[0m"

    result = _at(world)

    assert result.exit_code == 3
    assert keys["G100_APCA_API_KEY_ID"] not in result.stdout
    assert keys["G100_APCA_API_KEY_ID"] not in result.stderr
    assert "<redacted>" in result.stdout
    assert len(world.alpaca.posted) == 4
    expected = dict.fromkeys(
        world.alpaca.posted, "rejected: bad <redacted>\\nsecond\\tline\\x1b[0m"
    )
    assert _legs(result.stdout) == expected


def test_a_lone_surrogate_in_a_failed_reason_still_exits_3_with_a_sanitised_line(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    leg = dataclasses.replace(g100_leg("SPY", SubmitStatus.REJECTED), reason="bad \ud800 id")
    monkeypatch.setattr(cli, "run_g100_cycle", lambda deps, options: g100_report(orders=(leg,)))

    result = _at(world)

    assert result.exit_code == 3
    assert _legs(result.output) == {leg.request.client_order_id: "rejected: bad \\ud800 id"}


@pytest.mark.parametrize(
    ("sep", "escaped"),
    [
        ("\u2028", "\\u2028"),
        ("\u2029", "\\u2029"),
        ("\x85", "\\x85"),
        ("\x0b", "\\x0b"),
        ("\x0c", "\\x0c"),
        ("\r", "\\r"),
        ("\x1c", "\\x1c"),
    ],
)
def test_one_line_escapes_every_line_separator(sep: str, escaped: str) -> None:
    assert one_line(f"a{sep}b") == f"a{escaped}b"


def _forms(secret: str) -> list[str]:
    return [
        secret,
        repr(secret),
        repr(secret)[1:-1],
        secret.encode("unicode_escape").decode(),
        json.dumps(secret),
        json.dumps(secret)[1:-1],
        repr(secret.encode())[2:-1],
        repr(secret.encode()),
    ]


def _failing_save(
    world: G100World, monkeypatch: pytest.MonkeyPatch, make_cause: Callable[[], BaseException]
) -> Result:
    class _Failing(_SaveFails):
        def save(self, report: G100Report) -> None:
            raise make_cause()

    monkeypatch.setattr(
        cli,
        "build_g100_deps",
        lambda root: dataclasses.replace(world.deps(), reports=_Failing(world.deps().reports)),
    )
    return _at(world)


@pytest.mark.parametrize(
    "make_cause",
    [
        lambda s: ValueError((s,)),
        lambda s: ValueError(s.encode()),
        lambda s: ValueError(ValueError(s), "x"),
        lambda s: ValueError((ValueError(s),)),
    ],
    ids=["tuple-arg", "bytes-arg", "nested-exception", "nested-in-tuple"],
)
def test_a_container_arg_in_the_save_error_cause_never_leaks_a_credential(
    world: G100World,
    monkeypatch: pytest.MonkeyPatch,
    make_cause: Callable[[str], BaseException],
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", _SAVE_SECRET)

    result = _failing_save(world, monkeypatch, lambda: make_cause(_SAVE_SECRET))

    assert result.exit_code == 1
    for form in _forms(_SAVE_SECRET):
        assert form not in result.stderr
        assert form not in result.stdout
    [line] = [x for x in result.stderr.splitlines() if "was not saved" in x]
    assert "<redacted>" in line


@pytest.mark.parametrize("exit_code", [0, 1])
def test_a_save_error_cause_whose_str_raises_systemexit_still_reports_and_exits_1(
    world: G100World, monkeypatch: pytest.MonkeyPatch, exit_code: int
) -> None:
    class _ExitingError(Exception):
        def __str__(self) -> str:
            raise SystemExit(exit_code)

    result = _failing_save(world, monkeypatch, _ExitingError)

    assert result.exit_code == 1
    [line] = [x for x in result.stderr.splitlines() if "was not saved" in x]
    assert "<unprintable>" in line


def test_describe_cause_lets_a_keyboard_interrupt_through() -> None:
    class _InterruptedError(Exception):
        def __str__(self) -> str:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        cli._describe_cause(_InterruptedError())


def test_a_save_error_oserror_keeps_its_filename(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _failing_save(
        world, monkeypatch, lambda: OSError(2, "No such file", "/some/path/report.json")
    )

    assert result.exit_code == 1
    assert "/some/path/report.json" in result.stderr


def test_a_failed_leg_reason_with_the_credential_already_escaped_is_masked(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = _SAVE_SECRET
    monkeypatch.setenv("G100_APCA_API_KEY_ID", secret)
    reasons = (repr(secret)[1:-1], secret.encode("unicode_escape").decode())
    orders = tuple(
        dataclasses.replace(g100_leg(ticker, SubmitStatus.REJECTED), reason=f"bad {reason}")
        for ticker, reason in zip(("SPY", "QQQ"), reasons, strict=True)
    )
    monkeypatch.setattr(cli, "run_g100_cycle", lambda deps, options: g100_report(orders=orders))

    result = _at(world)

    assert result.exit_code == 3
    for form in _forms(secret):
        assert form not in result.stdout
        assert form not in result.stderr
    assert result.stdout.count("rejected: bad <redacted>") == 2


def test_the_save_error_cause_is_redacted_and_kept_on_one_line(
    world: G100World, monkeypatch: pytest.MonkeyPatch, keys: dict[str, str]
) -> None:
    class _Leaky(_SaveFails):
        def save(self, report: G100Report) -> None:
            raise OSError(f"cannot write {keys['G100_APCA_API_SECRET_KEY']}\nsecond\u2028line")

    monkeypatch.setattr(
        cli,
        "build_g100_deps",
        lambda root: dataclasses.replace(world.deps(), reports=_Leaky(world.deps().reports)),
    )

    result = _at(world)

    assert result.exit_code == 1
    assert keys["G100_APCA_API_SECRET_KEY"] not in result.stderr
    [line] = [x for x in result.stderr.splitlines() if "was not saved" in x]
    assert "<redacted>" in line
    assert "second" in line
    assert len(result.stderr.strip().splitlines()) == 1


def test_a_save_error_cause_never_leaks_a_credential_that_repr_would_escape(
    world: G100World, monkeypatch: pytest.MonkeyPatch, keys: dict[str, str]
) -> None:
    secret = "sec\\ret\nkey'\"\u2028tail"
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)

    class _Leaky(_SaveFails):
        def save(self, report: G100Report) -> None:
            raise OSError(f"cannot write {secret}")

    monkeypatch.setattr(
        cli,
        "build_g100_deps",
        lambda root: dataclasses.replace(world.deps(), reports=_Leaky(world.deps().reports)),
    )

    result = _at(world)

    assert result.exit_code == 1
    for form in (
        secret,
        repr(secret),
        repr(secret)[1:-1],
        secret.encode("unicode_escape").decode(),
    ):
        assert form not in result.stderr
        assert form not in result.stdout
    assert "sec\\\\ret" not in result.stderr
    [line] = [x for x in result.stderr.splitlines() if "was not saved" in x]
    assert "<redacted>" in line
    assert len(result.stderr.strip().splitlines()) == 1


_SAVE_SECRET = "sec\\ret\nkey'\"\u2028tail"


@pytest.mark.parametrize(
    "make_cause",
    [
        lambda s: KeyError(s),
        lambda s: ValueError("ctx", s),
        lambda s: OSError(5, s),
    ],
    ids=["KeyError", "ValueError-two-args", "OSError-errno"],
)
def test_a_save_error_cause_with_repr_escaping_args_never_leaks_a_credential(
    world: G100World, monkeypatch: pytest.MonkeyPatch, make_cause: Callable[[str], Exception]
) -> None:
    secret = _SAVE_SECRET
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)

    class _Leaky(_SaveFails):
        def save(self, report: G100Report) -> None:
            raise make_cause(secret)

    monkeypatch.setattr(
        cli,
        "build_g100_deps",
        lambda root: dataclasses.replace(world.deps(), reports=_Leaky(world.deps().reports)),
    )

    result = _at(world)

    assert result.exit_code == 1
    for form in (
        secret,
        repr(secret),
        repr(secret)[1:-1],
        secret.encode("unicode_escape").decode(),
    ):
        assert form not in result.stderr
        assert form not in result.stdout
    assert "sec\\\\ret" not in result.stderr
    [line] = [x for x in result.stderr.splitlines() if "was not saved" in x]
    assert "<redacted>" in line


def test_a_save_error_cause_whose_str_raises_still_reports_the_save_error(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _UnprintableError(Exception):
        def __str__(self) -> str:
            raise RuntimeError("boom")

    class _Broken(_SaveFails):
        def save(self, report: G100Report) -> None:
            raise _UnprintableError

    monkeypatch.setattr(
        cli,
        "build_g100_deps",
        lambda root: dataclasses.replace(world.deps(), reports=_Broken(world.deps().reports)),
    )

    result = _at(world)

    assert result.exit_code == 1
    [line] = [x for x in result.stderr.splitlines() if "was not saved" in x]
    assert "<unprintable>" in line


def test_a_failed_leg_reason_is_redacted_on_the_save_error_path(
    world: G100World, monkeypatch: pytest.MonkeyPatch, keys: dict[str, str]
) -> None:
    _broker_holds_the_env_keys(world, keys)
    world.alpaca.reject_sides = {"buy"}
    world.alpaca.reject_message = f"bad {keys['G100_APCA_API_SECRET_KEY']}\nsecond"
    monkeypatch.setattr(
        cli,
        "build_g100_deps",
        lambda root: dataclasses.replace(world.deps(), reports=_SaveFails(world.deps().reports)),
    )

    result = _at(world)

    assert result.exit_code == 1
    assert keys["G100_APCA_API_SECRET_KEY"] not in result.stdout
    assert keys["G100_APCA_API_SECRET_KEY"] not in result.stderr
    assert len(world.alpaca.posted) == 4
    expected = dict.fromkeys(world.alpaca.posted, "rejected: bad <redacted>\\nsecond")
    assert _legs(result.stdout) == expected


def test_a_save_error_after_a_rejected_submission_exits_1_without_the_failed_notice(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.alpaca.reject_sides = {"buy"}
    monkeypatch.setattr(
        cli,
        "build_g100_deps",
        lambda root: dataclasses.replace(world.deps(), reports=_SaveFails(world.deps().reports)),
    )

    result = _at(world)

    assert result.exit_code == 1
    assert len(world.alpaca.posted) == 4
    expected = dict.fromkeys(world.alpaca.posted, "rejected: insufficient buying power")
    assert _legs(result.stdout) == expected
    assert "the G100 report was not saved" in result.stderr
    assert "order(s) failed" not in result.stderr
    assert "order(s) failed" not in result.stdout


def test_an_error_leg_exits_3_with_its_reason(world: G100World) -> None:
    world.alpaca.post_status = 400

    result = _at(world)

    assert result.exit_code == 3
    legs = _legs(result.output)
    assert len(world.alpaca.posted) == 4
    assert set(legs) == set(world.alpaca.posted)
    assert all(text.startswith("error: ") and "HTTP 400" in text for text in legs.values())
    assert "g100: 4 order(s) failed; see report" in result.stderr


def test_an_all_ok_submitted_run_prints_no_failure_line(world: G100World) -> None:
    result = _at(world)

    assert result.exit_code == 0
    assert "failed" not in result.stderr


def test_a_declined_run_exits_0(world: G100World) -> None:
    world.answer(False)

    result = _at(world)

    assert result.exit_code == 0
    assert "status: declined" in result.output


def test_a_veto_exits_2_with_the_violations(world: G100World) -> None:
    world.alpaca.positions = {"QQQ": 5}

    result = _at(world)

    assert result.exit_code == 2
    assert "veto ticker:QQQ" in result.output


@pytest.mark.parametrize(
    ("setup", "messages"),
    [
        pytest.param(
            lambda w: setattr(w, "now", Clock(APRIL_MIDDAY)),
            ("outside the G100 window", "[error]"),
            id="window",
        ),
        pytest.param(
            lambda w: setattr(w, "interactive", False),
            ("no interactive terminal", "[no-tty]"),
            id="no-tty",
        ),
    ],
)
def test_a_refusal_exits_1(world: G100World, setup, messages: tuple[str, str]) -> None:
    setup(world)

    result = _at(world)

    assert result.exit_code == 1
    assert all(message in result.stderr for message in messages)
    assert f"the report is under {world.root / 'runs'}" in result.stderr


@pytest.mark.parametrize("flag", [["--any-time"], ["--as-of", "2025-02-28"]])
def test_dry_run_only_flags_without_dry_run_exit_1(world: G100World, flag: list[str]) -> None:
    result = _at(world, *flag)

    assert result.exit_code == 1
    assert "allowed only with --dry-run" in result.stderr


def test_an_interrupt_exits_1(world: G100World) -> None:
    world.alpaca.post_error = KeyboardInterrupt()

    result = _at(world)

    assert result.exit_code == 1
    assert "interrupted; the partial report is under" in result.stderr


def test_any_other_exception_exits_1_with_its_type(world: G100World) -> None:
    world.fresh_error = DataProviderError("down")

    result = _at(world)

    assert result.exit_code == 1
    assert "DataProviderError: down; the partial report is under" in result.stderr


def test_an_unsaved_report_still_prints_the_summary(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.now = Clock(APRIL_MIDDAY)
    monkeypatch.setattr(
        cli,
        "build_g100_deps",
        lambda root: dataclasses.replace(world.deps(), reports=BrokenReportStore()),
    )

    result = _at(world, "--dry-run", "--any-time")

    assert result.exit_code == 1
    assert "status: dry-run" in result.output
    assert "the G100 report was not saved" in result.stderr


_EXIT_0_OR_2 = {
    G100Status.SUBMITTED: 0,
    G100Status.NO_TRADES: 0,
    G100Status.DECLINED: 0,
    G100Status.DRY_RUN: 0,
    G100Status.VETOED: 2,
}


@pytest.mark.parametrize("status", list(G100Status), ids=lambda status: status.value)
def test_every_status_has_an_exit_code_and_an_unmapped_one_is_1(
    world: G100World, monkeypatch: pytest.MonkeyPatch, status: G100Status
) -> None:
    monkeypatch.setattr(cli, "run_g100_cycle", lambda deps, options: g100_report(status=status))

    result = _at(world)

    assert result.exit_code == _EXIT_0_OR_2.get(status, 1)
    assert f"status: {status.value}" in result.output


@pytest.mark.parametrize(
    "status", [s for s in G100Status if s is not G100Status.SUBMITTED], ids=lambda s: s.value
)
def test_a_failed_leg_only_changes_the_exit_of_a_submitted_run(
    world: G100World, monkeypatch: pytest.MonkeyPatch, status: G100Status
) -> None:
    failed = dataclasses.replace(g100_leg("SPY", SubmitStatus.REJECTED), reason="nope")
    monkeypatch.setattr(
        cli, "run_g100_cycle", lambda deps, options: g100_report(status=status, orders=(failed,))
    )

    result = _at(world)

    assert result.exit_code == _EXIT_0_OR_2.get(status, 1)
    assert "order(s) failed" not in result.stderr


def test_the_second_month_prints_the_tracking_line(world: G100World) -> None:
    march = world.run()
    world.fill_all(march)
    for leg in march.orders:
        world.alpaca.positions[leg.request.order.ticker] = leg.request.order.shares
    world.answer(False)
    world.now = Clock(APRIL_EVENING)

    result = _at(world)

    assert result.exit_code == 0
    assert "status: declined" in result.output
    assert "tracking: paper" in result.output
    assert "tracking error n/a" in result.output


# --- the root and the keys ---------------------------------------------------------------


def test_the_stock_root_is_refused_from_any_cwd_before_anything_is_built(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)  # a relative --root is anchored to the project, not the cwd
    built: list[Path] = []
    monkeypatch.setattr(cli, "build_g100_deps", lambda root: built.append(root))

    for root in ("data", "./data/../data", str(cli._project_root() / "data")):
        result = _invoke("--root", root)
        assert result.exit_code == 1
        assert "is the stock cycle's root or holds its reports" in result.stderr

    assert built == []


def test_a_root_holding_the_stock_reports_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runs = tmp_path / "book" / "runs"
    runs.mkdir(parents=True)
    (runs / "2026-01-02_220000.json").write_text(
        json.dumps({"outcome": "submitted"}), encoding="utf-8"
    )
    built: list[Path] = []
    monkeypatch.setattr(cli, "build_g100_deps", lambda root: built.append(root))

    result = _invoke("--root", str(tmp_path / "book"))

    assert result.exit_code == 1
    assert built == []
    assert [path.name for path in runs.iterdir()] == ["2026-01-02_220000.json"]


def test_the_stock_keys_are_never_used_for_the_g100_book(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Required (spec 6): APCA_* set, G100_* unset: refused without constructing the broker."""
    monkeypatch.setenv("APCA_API_KEY_ID", "stock-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "stock-secret")
    monkeypatch.delenv("G100_APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("G100_APCA_API_SECRET_KEY", raising=False)
    built: list[tuple] = []
    monkeypatch.setattr(cli, "AlpacaPaperBroker", lambda *args, **kwargs: built.append(args))
    monkeypatch.setattr(cli, "clock", Clock(MARCH_EVENING))

    result = _invoke("--root", str(tmp_path))

    assert result.exit_code == 1
    assert "G100_APCA_API_KEY_ID" in result.stderr
    assert built == []
    [report] = JsonG100ReportStore(tmp_path).load_all()
    assert (report.status, report.failed_stage) == (G100Status.ERROR, "keys")


def test_the_stock_key_id_as_the_g100_key_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("APCA_API_KEY_ID", "same-key")
    monkeypatch.setenv("G100_APCA_API_KEY_ID", "same-key")
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "g100-secret")
    built: list[tuple] = []
    monkeypatch.setattr(cli, "AlpacaPaperBroker", lambda *args, **kwargs: built.append(args))
    monkeypatch.setattr(cli, "clock", Clock(MARCH_EVENING))

    result = _invoke("--root", str(tmp_path))

    assert result.exit_code == 1
    assert "equals the stock APCA_API_KEY_ID" in result.stderr
    assert built == []


def test_an_unreadable_root_exits_1_with_a_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def denied(root: Path) -> bool:
        raise PermissionError("denied")

    built: list[Path] = []
    monkeypatch.setattr(cli, "holds_stock_reports", denied)
    monkeypatch.setattr(cli, "build_g100_deps", lambda root: built.append(root))

    result = _invoke("--root", str(tmp_path / "book"))

    assert result.exit_code == 1
    assert "cannot inspect --root" in result.stderr
    assert "PermissionError: denied" in result.stderr
    assert built == []


# --- the keys never reach the terminal ----------------------------------------------------

_KEYS = {
    "G100_APCA_API_KEY_ID": "g100-key-7f3a91",
    "G100_APCA_API_SECRET_KEY": "g100-secret-c41d08",
    "APCA_API_KEY_ID": "stock-key-52be77",
    "APCA_API_SECRET_KEY": "stock-secret-9a0e13",
}


def _leak(world: G100World) -> None:
    # only the G100 pair is masked: a G100 run never reads the stock APCA_* values
    g100_values = [v for name, v in _KEYS.items() if name.startswith("G100_")]
    world.fresh_error = DataProviderError("401 for " + " and ".join(g100_values))


@pytest.fixture
def keys(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    for name, value in _KEYS.items():
        monkeypatch.setenv(name, value)
    return _KEYS


def _broker_holds_the_env_keys(world: G100World, keys: dict[str, str]) -> None:
    """As in production: the broker sends the very G100 values the environment holds."""
    world.keys = G100Keys(
        key_id=keys["G100_APCA_API_KEY_ID"],
        secret_key=keys["G100_APCA_API_SECRET_KEY"],
        stock_key_id=keys["APCA_API_KEY_ID"],
    )


@pytest.mark.parametrize(
    "setup",
    [
        pytest.param(lambda w: None, id="submitted"),
        pytest.param(lambda w: setattr(w, "now", Clock(APRIL_MIDDAY)), id="window"),
        pytest.param(lambda w: setattr(w, "interactive", False), id="no-tty"),
        pytest.param(lambda w: setattr(w.alpaca, "positions", {"QQQ": 5}), id="veto"),
        pytest.param(
            lambda w: setattr(w.alpaca, "post_error", KeyboardInterrupt()), id="interrupt"
        ),
        pytest.param(_leak, id="exception-quoting-the-keys"),
    ],
)
def test_the_key_values_never_reach_stdout_or_stderr(
    world: G100World, keys: dict[str, str], setup
) -> None:
    setup(world)

    result = _at(world)

    for value in keys.values():
        assert value not in result.stdout
        assert value not in result.stderr


def test_an_exception_quoting_a_key_is_redacted(world: G100World, keys: dict[str, str]) -> None:
    _leak(world)

    result = _at(world)

    assert result.exit_code == 1
    assert "DataProviderError: 401 for <redacted> and <redacted>" in result.stderr
    assert result.stderr.count("<redacted>") == 2


def test_the_real_key_refusals_never_print_the_key_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, keys: dict[str, str]
) -> None:
    monkeypatch.setenv("G100_APCA_API_KEY_ID", keys["APCA_API_KEY_ID"])  # the same account
    monkeypatch.setattr(cli, "clock", Clock(MARCH_EVENING))

    result = _invoke("--root", str(tmp_path))

    assert result.exit_code == 1
    assert "equals the stock APCA_API_KEY_ID" in result.stderr
    for value in keys.values():
        assert value not in result.stdout
        assert value not in result.stderr


def test_r9_the_tracking_reason_never_prints_a_credential(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "g100-secret-c41d08"  # noqa: S105  # nosec B105 (fake test key)
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)
    excluded = TrackingExcluded(f"tracking unavailable: 401 for {secret}", None, None)
    monkeypatch.setattr(cli, "run_g100_cycle", lambda deps, options: g100_report(tracking=excluded))

    result = _at(world)

    assert "tracking: excluded" in result.stdout
    assert secret not in result.stdout
    assert secret not in result.stderr


def test_r10_a_refusal_echoing_a_credential_never_prints_it(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "g100-secret-r10"  # noqa: S105  # nosec B105 (fake test key)
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)

    def refuse(deps: object, options: object) -> G100Report:
        raise G100RefusedError(f"asset_class {secret!r} is not us_equity")

    monkeypatch.setattr(cli, "run_g100_cycle", refuse)

    result = _at(world)

    assert result.exit_code == 1
    assert "asset_class" in result.stderr
    assert secret not in result.stdout
    assert secret not in result.stderr


def test_r10_a_veto_text_echoing_a_credential_never_prints_it(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "g100-secret-r10"  # noqa: S105  # nosec B105 (fake test key)
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)
    vetoed = g100_report(violations=(Violation("weight:X", 0.3, 0.2, f"{secret} too big"),))
    monkeypatch.setattr(cli, "run_g100_cycle", lambda deps, options: vetoed)

    result = _at(world)

    assert "veto weight:X" in result.stdout
    assert secret not in result.stdout
    assert secret not in result.stderr


def test_r11_the_save_error_summary_never_prints_a_credential_in_a_veto_check(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "g100-secret-r11"  # noqa: S105  # nosec B105 (fake test key)
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)
    vetoed = g100_report(violations=(Violation(f"ticker:{secret}", 0.3, 0.2, "too big"),))
    monkeypatch.setattr(cli, "run_g100_cycle", lambda deps, options: vetoed)

    result = _at(world)

    assert "veto ticker:" in result.stdout
    assert secret not in result.stdout
    assert secret not in result.stderr


def test_r12_an_error_whose_ansi_codes_hide_a_credential_never_prints_it(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "g100-secret-r12"  # noqa: S105  # nosec B105 (fake test key)
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)

    def crash(deps: object, options: object) -> G100Report:
        raise RuntimeError("bad position g100-\x1b[0msecret-r12")

    monkeypatch.setattr(cli, "run_g100_cycle", crash)

    result = _at(world)

    assert result.exit_code == 1
    assert "RuntimeError: bad position" in result.stderr
    assert secret not in result.stdout
    assert secret not in result.stderr


def test_r12_a_veto_whose_fields_join_into_a_credential_never_prints_it(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "g100: secret-r12"  # noqa: S105  # nosec B105 (fake test key)
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)
    vetoed = g100_report(violations=(Violation("g100", 0.3, 0.2, "secret-r12"),))
    monkeypatch.setattr(cli, "run_g100_cycle", lambda deps, options: vetoed)

    result = _at(world)

    assert "veto" in result.stdout
    assert secret not in result.stdout
    assert secret not in result.stderr


def test_r12_a_client_order_id_holding_a_credential_is_masked_on_display(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "g100-secret-r12"  # noqa: S105  # nosec B105 (fake test key)
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)
    sent = g100_report(orders=(g100_leg(secret, SubmitStatus.ACCEPTED),))
    monkeypatch.setattr(cli, "run_g100_cycle", lambda deps, options: sent)

    result = _at(world)

    assert "ACCEPTED".lower() in result.stdout.lower()
    assert secret not in result.stdout
    assert sent.orders[0].request.client_order_id.endswith("buy-10")  # storage is unchanged
    assert secret in sent.orders[0].request.client_order_id


def test_r13_the_error_prefix_is_masked_with_the_rest_of_the_line(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "error: RuntimeError: hidden"  # noqa: S105  # nosec B105 (fake test key)
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)

    def crash(deps: object, options: object) -> G100Report:
        raise RuntimeError("hidden")

    monkeypatch.setattr(cli, "run_g100_cycle", crash)

    result = _at(world)

    assert result.exit_code == 1
    assert secret not in result.stderr


def test_r13_a_summary_label_is_masked_with_the_rest_of_the_line(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "tracking: none"  # noqa: S105  # nosec B105 (fake test key)
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)
    monkeypatch.setattr(cli, "run_g100_cycle", lambda deps, options: g100_report())

    result = _at(world)

    assert secret not in result.stdout


def test_r13_the_save_error_line_is_masked_with_its_label(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "error: the G100 report was not saved: OSError: disk"  # noqa: S105  # nosec B105
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)

    def unsaved(deps: object, options: object) -> G100Report:
        raise cli.G100ReportSaveError(g100_report()) from OSError("disk")

    monkeypatch.setattr(cli, "run_g100_cycle", unsaved)

    result = _at(world)

    assert result.exit_code == 1
    assert secret not in result.stderr


def test_r14_the_failed_order_notice_is_masked_with_its_label(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "g100: 4 order(s) failed; see report"  # noqa: S105  # nosec B105 (fake test key)
    monkeypatch.setenv("G100_APCA_EXTRA_TOKEN", secret)
    world.alpaca.reject_sides = {"buy"}

    result = _at(world)

    assert result.exit_code == 3
    assert secret not in result.stderr


def test_r14_a_credential_with_a_newline_in_the_root_is_masked_in_the_summary(
    world: G100World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    secret = "ro\not"  # noqa: S105  # nosec B105 (fake test key holding a newline)
    monkeypatch.setenv("G100_APCA_EXTRA_TOKEN", secret)
    monkeypatch.setattr(cli, "run_g100_cycle", lambda deps, options: g100_report())

    result = _invoke("--root", str(tmp_path / secret))

    assert result.exit_code == 0
    assert secret not in result.stdout
    assert "ro" + "\n" + "ot" not in result.stdout


def test_build_g100_deps_wires_the_real_adapters(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("G100_APCA_API_KEY_ID", "g100-key")
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "g100-secret")
    monkeypatch.setenv("APCA_API_KEY_ID", "stock-key")

    deps = cli.build_g100_deps(tmp_path)

    assert deps.keys == G100Keys("g100-key", "g100-secret", "stock-key")
    assert isinstance(deps.make_broker("g100-key", "g100-secret"), AlpacaPaperBroker)
    day = date(2025, 4, 1)
    fresh = deps.fresh_bars(day)
    assert isinstance(fresh, YFinanceEtfBars)
    assert (fresh._auto_adjust, fresh._clock()) == (False, day)  # price-only, clock as_of + 1
    cached = deps.cached_bars(day)
    assert isinstance(cached, CachingEtfBars)
    assert (cached._dir, cached._clock()) == (tmp_path / "cache" / "etf-raw", day)
    assert (cached._inner._auto_adjust, cached._inner._clock()) == (False, day)
    assert deps.now is cli.clock
    assert isinstance(deps.gate, ConsoleApprovalGate)
    assert deps.is_interactive is stdin_is_interactive
    assert isinstance(deps.lock, FileCycleLock)
    assert deps.lock.path == tmp_path / "cycle.lock"
    assert isinstance(deps.reports, JsonG100ReportStore)
    assert isinstance(deps.fills, JsonFillStore)
    assert isinstance(deps.snapshots, JsonSnapshotStore)


# --- Codex round 5: redaction must never raise, and must leave no fragment ---------------


def _only_apca(monkeypatch: pytest.MonkeyPatch, **values: str) -> None:
    for name in [n for n in os.environ if n.startswith(("G100_APCA_", "APCA_"))]:
        monkeypatch.delenv(name)
    for name, value in values.items():
        monkeypatch.setenv(name, value)


def _rejected_legs(reasons: list[str]) -> tuple[G100Leg, ...]:
    return tuple(
        dataclasses.replace(g100_leg(f"T{i}", SubmitStatus.REJECTED), reason=reason)
        for i, reason in enumerate(reasons)
    )


def _quote_forms(secret: str) -> list[str]:
    """Every quoting of ``secret`` repr/ascii/json can produce, with both quote escapings."""
    forms: set[str] = {secret}
    for body in (
        repr(secret)[1:-1],
        ascii(secret)[1:-1],
        json.dumps(secret)[1:-1],
        json.dumps(secret, ensure_ascii=False)[1:-1],
    ):
        plain = body.replace("\\'", "'").replace('\\"', '"')
        forms |= {body, plain.replace("'", "\\'"), plain.replace('"', '\\"')}
    return sorted(forms)


_QUOTED_SECRETS = [
    pytest.param("pa'ss\"w\u00e9\\rd", id="both-quotes"),
    pytest.param("it's \u00e9 key", id="single-quote"),
    pytest.param('say "hi" \u00e9 now', id="double-quote"),
]


def test_a_surrogate_escaped_env_value_never_breaks_a_failed_submission(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("G100_APCA_API_KEY_ID", "key-\udcff-value")
    [leg] = _rejected_legs(["bad key-\udcff-value end"])
    monkeypatch.setattr(cli, "run_g100_cycle", lambda deps, options: g100_report(orders=(leg,)))

    result = _at(world)

    assert result.exit_code == 3
    assert _legs(result.output) == {leg.request.client_order_id: "rejected: bad <redacted> end"}


def test_a_surrogate_escaped_env_value_never_hides_the_save_error_line(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("G100_APCA_API_KEY_ID", "key-\udcff-value")

    result = _failing_save(world, monkeypatch, lambda: OSError("cannot write key-\udcff-value"))

    assert result.exit_code == 1
    [line] = [x for x in result.stderr.splitlines() if "was not saved" in x]
    assert "<redacted>" in line


@pytest.mark.parametrize("secret", _QUOTED_SECRETS)
def test_every_quote_escaping_of_a_credential_is_masked_in_a_failed_reason(
    world: G100World, monkeypatch: pytest.MonkeyPatch, secret: str
) -> None:
    monkeypatch.setenv("G100_APCA_API_KEY_ID", secret)
    forms = _quote_forms(secret)
    legs = _rejected_legs([f"bad {form}" for form in forms])
    monkeypatch.setattr(cli, "run_g100_cycle", lambda deps, options: g100_report(orders=legs))

    result = _at(world)

    assert result.exit_code == 3
    assert list(_legs(result.stdout).values()) == ["rejected: bad <redacted>"] * len(forms)


@pytest.mark.parametrize("secret", _QUOTED_SECRETS)
def test_every_quote_escaping_of_a_credential_is_masked_in_a_save_error_cause(
    world: G100World, monkeypatch: pytest.MonkeyPatch, secret: str
) -> None:
    monkeypatch.setenv("G100_APCA_API_KEY_ID", secret)
    forms = _quote_forms(secret)

    result = _failing_save(world, monkeypatch, lambda: OSError(" | ".join(forms)))

    assert result.exit_code == 1
    [line] = [x for x in result.stderr.splitlines() if "was not saved" in x]
    assert line.endswith(" | ".join(["<redacted>"] * len(forms)))


def test_crossing_variants_leave_no_fragment_and_the_result_is_stable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, second = "abcdefgh", "efghijkl"
    outputs = []
    for order in ((first, second), (second, first)):
        _only_apca(monkeypatch)
        for i, value in enumerate(order):
            monkeypatch.setenv(f"G100_APCA_V{i}", value)
        outputs.append(redacted("xx abcdefghijkl yy"))

    assert outputs == ["xx <redacted> yy"] * 2
    for secret in (first, second):
        assert not any(secret[i : i + 4] in outputs[0] for i in range(len(secret) - 3))


def test_adjacent_credentials_collapse_into_one_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    _only_apca(monkeypatch, G100_APCA_A="abcdefgh", G100_APCA_B="wxyz1234")

    assert redacted("k abcdefghwxyz1234 k") == "k <redacted> k"


def test_a_later_credential_never_rewrites_an_earlier_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    _only_apca(monkeypatch, G100_APCA_A="abcdefgh", G100_APCA_B="redacte")

    out = redacted("abcdefgh")

    assert "abcdefgh" not in out
    assert "redacte" not in out
    assert out in {"<redacted>", "[redacted]", "***", "#", ""}


@pytest.mark.parametrize("value", ["ab", "abc", " ab ", "   ", "\t\n"])
def test_a_short_or_blank_env_value_is_ignored(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    _only_apca(monkeypatch, G100_APCA_A=value)
    text = "a table of abacus, ab abc  x\ty   z\t\nw"

    assert redacted(text) == text


def test_a_padded_credential_is_masked_without_its_padding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _only_apca(monkeypatch, G100_APCA_A=" tok3nvalue \n")

    assert redacted("echo tok3nvalue ok") == "echo <redacted> ok"
    assert redacted("echo  tok3nvalue\n ok") == "echo  <redacted>\n ok"


def test_a_str_subclass_cause_text_cannot_exit_the_process(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _EvilStr(str):
        def __format__(self, spec: str) -> str:
            raise SystemExit(0)

        def __add__(self, other: str) -> str:
            raise SystemExit(0)

        def __radd__(self, other: str) -> str:
            raise SystemExit(0)

    class _EvilError(Exception):
        def __str__(self) -> str:
            return _EvilStr("boom")

    result = _failing_save(world, monkeypatch, _EvilError)

    assert result.exit_code == 1
    [line] = [x for x in result.stderr.splitlines() if "was not saved" in x]
    assert "boom" in line or "<unprintable>" in line


def test_escaping_after_redaction_cannot_rebuild_a_credential(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "foo\\nbar"
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)
    assert cli._safe_line("x foo\nbar y") == "x <redacted> y"
    [leg] = _rejected_legs(["bad foo\nbar end"])
    monkeypatch.setattr(cli, "run_g100_cycle", lambda deps, options: g100_report(orders=(leg,)))

    result = _at(world)

    assert result.exit_code == 3
    assert secret not in result.stdout
    assert _legs(result.stdout) == {leg.request.client_order_id: "rejected: bad <redacted> end"}


def test_escaping_after_redaction_cannot_rebuild_a_credential_in_a_save_error(
    world: G100World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "foo\\nbar")

    result = _failing_save(world, monkeypatch, lambda: OSError("cannot write foo\nbar"))

    assert result.exit_code == 1
    assert "foo\\nbar" not in result.stderr
    [line] = [x for x in result.stderr.splitlines() if "was not saved" in x]
    assert "<redacted>" in line
