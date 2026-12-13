"""Tests for the JSON breaker reset store."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from hedge_fund.adapters.account.json_reset import JsonBreakerResetStore
from hedge_fund.ports.breaker import BreakerResetStore, BreakerResetStoreError

DAY = date(2026, 10, 23)
AT = datetime(2026, 10, 23, 14, 5, 6, 789, tzinfo=UTC)


def _files(root: Path) -> list[Path]:
    return sorted((root / "breaker").iterdir())


def _write(root: Path, name: str, body: Any) -> None:
    path = root / "breaker" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body if isinstance(body, str) else json.dumps(body), encoding="utf-8")


def test_the_store_is_a_breaker_reset_store(tmp_path: Path) -> None:
    store: BreakerResetStore = JsonBreakerResetStore(tmp_path)
    assert store.latest() is None


def test_no_directory_means_no_reset(tmp_path: Path) -> None:
    assert JsonBreakerResetStore(tmp_path / "missing").latest() is None


def test_a_record_round_trips(tmp_path: Path) -> None:
    store = JsonBreakerResetStore(tmp_path)
    store.record(DAY, recorded_at=AT)
    [path] = _files(tmp_path)
    assert path.name == "2026-10-23_140506000789.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "reset_at": "2026-10-23",
        "recorded_at": "2026-10-23T14:05:06.000789+00:00",
    }
    assert JsonBreakerResetStore(tmp_path).latest() == DAY


def test_the_latest_is_the_greatest_reset_date_not_the_last_written(tmp_path: Path) -> None:
    store = JsonBreakerResetStore(tmp_path)
    store.record(date(2026, 11, 2), recorded_at=AT)
    store.record(date(2026, 10, 1), recorded_at=AT + timedelta(hours=1))
    assert store.latest() == date(2026, 11, 2)


def test_the_name_carries_the_utc_time_of_a_non_utc_instant(tmp_path: Path) -> None:
    eastern = datetime(2026, 10, 23, 10, 0, 0, tzinfo=timezone(timedelta(hours=-4)))
    JsonBreakerResetStore(tmp_path).record(DAY, recorded_at=eastern)
    [path] = _files(tmp_path)
    assert path.name == "2026-10-23_140000000000.json"


def test_the_same_instant_is_never_overwritten(tmp_path: Path) -> None:
    store = JsonBreakerResetStore(tmp_path)
    store.record(DAY, recorded_at=AT)
    with pytest.raises(FileExistsError):
        store.record(DAY, recorded_at=AT)
    assert len(_files(tmp_path)) == 1


def test_a_naive_recorded_at_is_refused_and_writes_nothing(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="UTC offset"):
        JsonBreakerResetStore(tmp_path).record(DAY, recorded_at=datetime(2026, 10, 23, 14))
    assert not (tmp_path / "breaker").exists()


GOOD = {"reset_at": "2026-10-23", "recorded_at": "2026-10-23T14:05:06+00:00"}


@pytest.mark.parametrize(
    ("name", "body", "match"),
    [
        ("2026-10-23_1.json", "{not json", "malformed reset record"),
        ("2026-10-23_1.json", [], "exactly the keys"),
        ("2026-10-23_1.json", {"reset_at": "2026-10-23"}, "exactly the keys"),
        ("2026-10-23_1.json", {**GOOD, "extra": 1}, "exactly the keys"),
        ("2026-10-23_1.json", {**GOOD, "reset_at": 5}, "malformed reset record"),
        ("2026-10-23_1.json", {**GOOD, "reset_at": "not a date"}, "malformed reset record"),
        ("2026-10-23_1.json", {**GOOD, "recorded_at": "2026-10-23T14:05:06"}, "UTC offset"),
        ("2026-10-24_1.json", GOOD, "date mismatch"),
    ],
)
def test_a_bad_record_raises_naming_the_file(
    tmp_path: Path, name: str, body: Any, match: str
) -> None:
    _write(tmp_path, name, body)
    with pytest.raises(BreakerResetStoreError, match=rf"{name}.*{match}"):
        JsonBreakerResetStore(tmp_path).latest()


def test_a_good_record_beside_a_bad_one_still_raises(tmp_path: Path) -> None:
    JsonBreakerResetStore(tmp_path).record(DAY, recorded_at=AT)
    _write(tmp_path, "2026-11-01_1.json", "garbage")
    with pytest.raises(BreakerResetStoreError):
        JsonBreakerResetStore(tmp_path).latest()
