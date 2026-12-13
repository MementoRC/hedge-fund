"""The static-mix CLI command (offline: build_etf_bars and the clock are monkeypatched)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from hedge_fund import cli
from hedge_fund.adapters.data.etf_cache import CachingEtfBars
from hedge_fund.engine.allocation.pass_rule import Verdict
from hedge_fund.engine.allocation.periods import Period
from hedge_fund.services import static_mix
from tests.etf_bars import FakeEtfBars, synthetic_bars

runner = CliRunner()
REAL_PROJECT_ROOT = cli._project_root
DATA = synthetic_bars(date(2005, 1, 3), date(2023, 6, 30))  # past 2023 for the holdout
NOW = datetime(2023, 7, 3, 15, tzinfo=UTC)
VALIDATION_PASS = {
    "period": "validation",
    "end": "2022-12-30",
    "core": ["ERC5"],
    "verdicts": [{"candidate": "IV5", "passed": False}, {"candidate": "ERC5", "passed": True}],
}


@pytest.fixture
def fake(monkeypatch) -> FakeEtfBars:
    bars = FakeEtfBars(DATA)
    monkeypatch.setattr(cli, "build_etf_bars", lambda cache: bars)
    monkeypatch.setattr(cli, "clock", lambda: NOW)
    return bars


@pytest.fixture(autouse=True)
def project(monkeypatch, tmp_path) -> Path:
    """A stand-in project root, so a holdout run never writes into the real repo."""
    root = tmp_path / "project"
    monkeypatch.setattr(cli, "_project_root", lambda: root)
    return root


def _holdout(root: Path) -> list[str]:
    return ["static-mix", "--period", "holdout", "--unseal-holdout", "--root", str(root)]


def _json(path: Path, body: dict) -> Path:
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def test_static_mix_runs_the_research_period_by_default(fake, tmp_path):
    out = tmp_path / "research.json"

    result = runner.invoke(cli.app, ["static-mix", "--out", str(out)])

    assert result.exit_code == 0, result.output
    body = json.loads(out.read_text(encoding="utf-8"))
    assert body["period"] == "research"
    assert body["end"] == "2018-12-31"
    assert body["core"] is None
    assert [verdict["candidate"] for verdict in body["verdicts"]] == ["IV5", "ERC5"]
    assert "static mix, research:" in result.stdout
    assert "IV5: " in result.stdout
    assert "core:" not in result.stdout
    assert f"results: {out}" in result.stdout


def test_research_and_validation_need_an_out_path(fake):
    result = runner.invoke(cli.app, ["static-mix"])

    assert result.exit_code == 1
    assert "--out is required" in result.stderr
    assert fake.calls == []


def test_the_unsealed_holdout_runs_once_to_the_fixed_path(fake, tmp_path, project):
    passed = _json(tmp_path / "validation.json", VALIDATION_PASS)
    args = [*_holdout(tmp_path), "--validation-results", str(passed)]

    first = runner.invoke(cli.app, args)
    second = runner.invoke(cli.app, args)

    assert first.exit_code == 0, first.output
    body = json.loads((project / "data/results/static-mix-holdout.json").read_text("utf-8"))
    assert body["period"] == "holdout"
    assert "core: " in first.stdout
    assert second.exit_code == 1
    assert "already exists" in second.stderr
    assert len(fake.calls) == 1


def test_the_holdout_results_stay_in_one_place_whatever_the_root(fake, tmp_path, project):
    passed = _json(tmp_path / "validation.json", VALIDATION_PASS)
    first_root, second_root = tmp_path / "first", tmp_path / "second"

    first = runner.invoke(cli.app, [*_holdout(first_root), "--validation-results", str(passed)])
    second = runner.invoke(cli.app, [*_holdout(second_root), "--validation-results", str(passed)])

    assert first.exit_code == 0, first.output
    assert f"results: {project / 'data/results/static-mix-holdout.json'}" in first.stdout
    assert not (first_root / "results").exists()
    assert second.exit_code == 1
    assert "already exists" in second.stderr
    assert len(fake.calls) == 1


@pytest.mark.parametrize("period", ["research", "validation"])
def test_research_and_validation_refuse_the_holdout_results_path(fake, project, period):
    fixed = project / "data/results/static-mix-holdout.json"

    result = runner.invoke(cli.app, ["static-mix", "--period", period, "--out", str(fixed)])

    assert result.exit_code == 1
    assert "reserved for the holdout" in result.stderr
    assert fake.calls == []
    assert not fixed.exists()


def test_the_holdout_refuses_an_out_path(fake, tmp_path):
    passed = _json(tmp_path / "validation.json", VALIDATION_PASS)
    args = [
        *_holdout(tmp_path),
        "--validation-results",
        str(passed),
        "--out",
        str(tmp_path / "h.json"),
    ]

    result = runner.invoke(cli.app, args)

    assert result.exit_code == 1
    assert "always go to" in result.stderr
    assert fake.calls == []


@pytest.mark.parametrize(
    "content",
    [
        None,
        json.dumps({**VALIDATION_PASS, "verdicts": [{"candidate": "IV5", "passed": False}]}),
        json.dumps({**VALIDATION_PASS, "period": "research"}),
        json.dumps({**VALIDATION_PASS, "end": "2018-12-31"}),
        json.dumps({**VALIDATION_PASS, "core": []}),
        "not json",  # malformed file
        "[]",  # valid JSON of the wrong shape
        json.dumps({**VALIDATION_PASS, "verdicts": [{"candidate": "ERC5", "passed": "false"}]}),
        json.dumps({**VALIDATION_PASS, "verdicts": [{"candidate": "ERC5", "passed": "true"}]}),
        json.dumps({**VALIDATION_PASS, "core": "x"}),
        json.dumps({**VALIDATION_PASS, "verdicts": {"candidate": "ERC5", "passed": True}}),
        json.dumps({**VALIDATION_PASS, "verdicts": "passed"}),
        json.dumps({**VALIDATION_PASS, "verdicts": [{"candidate": "ERC5", "passed": True}]}),
        json.dumps(
            {
                **VALIDATION_PASS,
                "verdicts": [*VALIDATION_PASS["verdicts"], {"candidate": "X9", "passed": True}],
            }
        ),
        json.dumps(  # duplicate verdicts for one candidate
            {
                **VALIDATION_PASS,
                "verdicts": [*VALIDATION_PASS["verdicts"], {"candidate": "IV5", "passed": True}],
            }
        ),
        json.dumps(  # a non-boolean verdict on a candidate outside the core
            {
                **VALIDATION_PASS,
                "verdicts": [
                    {"candidate": "IV5", "passed": "no"},
                    {"candidate": "ERC5", "passed": True},
                ],
            }
        ),
        json.dumps({**VALIDATION_PASS, "core": ["IV5"]}),  # a candidate that did not pass
        json.dumps({**VALIDATION_PASS, "core": ["ERC5", "G100"]}),  # not a candidate
        json.dumps({**VALIDATION_PASS, "verdicts": ["IV5", "ERC5"]}),
    ],
)
def test_the_holdout_needs_a_recorded_validation_pass(fake, tmp_path, content):
    args = _holdout(tmp_path)
    if content is not None:
        path = tmp_path / "validation.json"
        path.write_text(content, encoding="utf-8")
        args += ["--validation-results", str(path)]

    result = runner.invoke(cli.app, args)

    assert result.exit_code == 1
    assert "needs --validation-results" in result.stderr
    assert fake.calls == []


def test_the_holdout_refuses_a_missing_validation_file(fake, tmp_path):
    args = [*_holdout(tmp_path), "--validation-results", str(tmp_path / "absent.json")]

    result = runner.invoke(cli.app, args)

    assert result.exit_code == 1
    assert "needs --validation-results" in result.stderr
    assert fake.calls == []


def test_a_written_validation_file_round_trips_through_the_holdout_gate(fake, tmp_path):
    out = tmp_path / "validation.json"
    validation = runner.invoke(cli.app, ["static-mix", "--period", "validation", "--out", str(out)])
    assert validation.exit_code == 0, validation.output
    body = json.loads(out.read_text(encoding="utf-8"))
    validation_calls = len(fake.calls)

    holdout = runner.invoke(cli.app, [*_holdout(tmp_path), "--validation-results", str(out)])

    # The synthetic bars pass no candidate: the core falls back to G100, which is no pass.
    assert body["core"] == ["G100"]
    assert [verdict["passed"] for verdict in body["verdicts"]] == [False, False]
    assert holdout.exit_code == 1
    assert "needs --validation-results" in holdout.stderr
    assert len(fake.calls) == validation_calls


def test_a_passing_validation_file_unseals_the_holdout(fake, tmp_path, monkeypatch, project):
    # Only the pass/fail decision is forced; the report, the JSON and its end date stay real.
    monkeypatch.setattr(
        static_mix,
        "validation_verdict",
        lambda candidate, vs_g100, vs_g80, dsr: Verdict(candidate, Period.VALIDATION, True, ()),
    )
    out = tmp_path / "validation.json"
    validation = runner.invoke(cli.app, ["static-mix", "--period", "validation", "--out", str(out)])
    assert validation.exit_code == 0, validation.output
    body = json.loads(out.read_text(encoding="utf-8"))
    validation_calls = len(fake.calls)

    holdout = runner.invoke(cli.app, [*_holdout(tmp_path), "--validation-results", str(out)])

    assert body["end"] == "2022-12-30"  # the last trading day, not the window's Saturday end
    assert body["core"] == ["IV5", "ERC5"]
    assert holdout.exit_code == 0, holdout.output
    assert (project / "data/results/static-mix-holdout.json").is_file()
    assert len(fake.calls) > validation_calls


@pytest.mark.parametrize("end", ["2022-11-30", "2023-01-03", "not-a-date"])
def test_the_holdout_refuses_a_validation_end_outside_the_final_week(fake, tmp_path, end):
    path = _json(tmp_path / "validation.json", {**VALIDATION_PASS, "end": end})

    result = runner.invoke(cli.app, [*_holdout(tmp_path), "--validation-results", str(path)])

    assert result.exit_code == 1
    assert "needs --validation-results" in result.stderr
    assert fake.calls == []


@pytest.mark.parametrize(
    ("end", "accepted"),
    [("2022-12-24", False), ("2022-12-25", True), ("2022-12-31", True), ("2023-01-01", False)],
)
def test_the_validation_end_boundaries(end, accepted):
    assert cli._ends_the_validation_window(end) is accepted


def test_static_mix_refuses_the_sealed_holdout(fake, tmp_path):
    out = tmp_path / "holdout.json"

    result = runner.invoke(cli.app, ["static-mix", "--period", "holdout", "--out", str(out)])

    assert result.exit_code == 1
    assert "HoldoutSealedError" in result.stderr
    assert fake.calls == []
    assert not out.exists()


def test_static_mix_refuses_an_existing_results_file(fake, tmp_path):
    out = tmp_path / "research.json"
    out.write_text("{}", encoding="utf-8")

    result = runner.invoke(cli.app, ["static-mix", "--out", str(out)])

    assert result.exit_code == 1
    assert "already exists" in result.stderr
    assert fake.calls == []


def test_a_relative_root_resolves_from_the_project_root_not_the_cwd(fake, tmp_path, monkeypatch):
    seen: list[Path] = []
    monkeypatch.setattr(cli, "_project_root", REAL_PROJECT_ROOT)  # undo the autouse stand-in
    monkeypatch.setattr(cli, "build_etf_bars", lambda cache: seen.append(cache) or fake)
    project = Path(cli.__file__).resolve().parents[2]
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    default = runner.invoke(cli.app, ["static-mix", "--out", str(tmp_path / "a.json")])
    relative = runner.invoke(
        cli.app, ["static-mix", "--out", str(tmp_path / "b.json"), "--root", "store"]
    )
    absolute = runner.invoke(
        cli.app, ["static-mix", "--out", str(tmp_path / "c.json"), "--root", str(tmp_path / "abs")]
    )

    assert (default.exit_code, relative.exit_code, absolute.exit_code) == (0, 0, 0)
    assert seen == [
        project / "data" / "cache" / "etf",
        project / "store" / "cache" / "etf",
        tmp_path / "abs" / "cache" / "etf",
    ]
    assert (project / "pixi.toml").is_file()


def test_the_holdout_has_its_own_etf_cache(fake, tmp_path, project, monkeypatch):
    seen: list[Path] = []
    monkeypatch.setattr(cli, "build_etf_bars", lambda cache: seen.append(cache) or fake)
    passed = _json(tmp_path / "validation.json", VALIDATION_PASS)
    out = tmp_path / "validation-run.json"

    validation = runner.invoke(cli.app, ["static-mix", "--period", "validation", "--out", str(out)])
    holdout = runner.invoke(cli.app, [*_holdout(tmp_path), "--validation-results", str(passed)])

    assert (validation.exit_code, holdout.exit_code) == (0, 0)
    assert seen == [project / "data" / "cache" / "etf", tmp_path / "cache" / "etf-holdout"]


def test_the_project_root_needs_a_pixi_toml_above_the_package(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "pkg" / "cli.py"))

    with pytest.raises(FileNotFoundError, match="pixi.toml"):
        REAL_PROJECT_ROOT()


def test_build_etf_bars_puts_yfinance_behind_the_cache(tmp_path):
    assert isinstance(cli.build_etf_bars(tmp_path), CachingEtfBars)
