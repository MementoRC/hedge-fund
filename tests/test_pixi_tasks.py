"""The pixi tasks the docs and the dashboard's empty state name."""

from __future__ import annotations

import tomllib
from pathlib import Path

PIXI = Path(__file__).resolve().parents[1] / "pixi.toml"


def test_the_dev_feature_has_a_demo_task_that_builds_data_demo() -> None:
    tasks = tomllib.loads(PIXI.read_text(encoding="utf-8"))["feature"]["dev"]["tasks"]

    assert tasks["demo"] == "hedge-fund demo build --root data/demo"


def test_the_test_task_fails_below_full_coverage() -> None:
    tasks = tomllib.loads(PIXI.read_text(encoding="utf-8"))["feature"]["ci"]["tasks"]

    assert tasks["test"] == (
        "pytest tests/ --cov=hedge_fund --cov-report=term-missing --cov-fail-under=100"
    )


def _manifest() -> dict:
    return tomllib.loads(PIXI.read_text(encoding="utf-8"))


def test_the_site_feature_adds_mkdocs_material() -> None:
    deps = _manifest()["feature"]["site"]["dependencies"]

    assert deps["mkdocs-material"] == ">=9.5"


def test_the_site_environment_is_ci_dev_and_site_in_the_default_solve_group() -> None:
    env = _manifest()["environments"]["site"]

    assert env == {"features": ["ci", "dev", "site"], "solve-group": "default"}


def test_the_site_task_generates_the_pages_then_builds_the_site_strictly() -> None:
    tasks = _manifest()["feature"]["site"]["tasks"]

    assert tasks["site"] == (
        "hedge-fund site build --root data/demo --stats-dir . && "
        "mkdocs build --strict -f website/mkdocs.yml -d ../_site"
    )


def test_dev_and_ci_stay_free_of_mkdocs() -> None:
    features = _manifest()["feature"]

    for name in ("dev", "ci", "py312"):
        assert not any("mkdocs" in dep for dep in features[name].get("dependencies", {}))
    assert not any("mkdocs" in dep for dep in _manifest()["dependencies"])


def test_the_app_task_launches_the_dashboard_entry_point() -> None:
    tasks = _manifest()["feature"]["dev"]["tasks"]

    assert tasks["app"] == "streamlit run app.py"


LOCK = PIXI.with_name("pixi.lock")


def test_plotly_is_pinned_to_the_series_the_golden_chart_json_was_made_with() -> None:
    assert _manifest()["dependencies"]["plotly"] == ">=7.1,<7.2"


def test_defusedxml_is_a_runtime_dependency_of_every_environment() -> None:
    assert _manifest()["dependencies"]["defusedxml"] == ">=0.7.1"


def test_the_lock_resolves_plotly_7_1_0_and_defusedxml() -> None:
    lock = LOCK.read_text(encoding="utf-8")

    assert "/plotly-7.1.0-" in lock
    assert "/defusedxml-" in lock


def test_the_g100_cycle_task_runs_the_g100_book() -> None:
    assert _manifest()["tasks"]["g100-cycle"] == "hedge-fund g100-cycle"
