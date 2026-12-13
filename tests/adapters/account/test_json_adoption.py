"""The adoption marker: write-once JSON naming the account a root took over."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from hedge_fund.adapters.account.json_adoption import JsonAdoptionStore
from hedge_fund.domain.account import Adoption

ADOPTION = Adoption(account_id="a1b2-c3", adopted_at=datetime(2026, 10, 1, 12, 30, tzinfo=UTC))


def test_a_saved_adoption_is_written_under_the_root_and_loads_back(tmp_path: Path) -> None:
    store = JsonAdoptionStore(tmp_path)
    store.save(ADOPTION)
    [path] = (tmp_path / "adoption").iterdir()
    assert path.name == "a1b2-c3.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "account_id": "a1b2-c3",
        "adopted_at": "2026-10-01T12:30:00+00:00",
    }
    assert store.load("a1b2-c3") == ADOPTION


def test_an_account_without_a_marker_loads_none(tmp_path: Path) -> None:
    assert JsonAdoptionStore(tmp_path).load("a1b2-c3") is None
    JsonAdoptionStore(tmp_path).save(ADOPTION)
    assert JsonAdoptionStore(tmp_path).load("other") is None


def test_a_marker_is_never_overwritten(tmp_path: Path) -> None:
    store = JsonAdoptionStore(tmp_path)
    store.save(ADOPTION)
    later = Adoption(account_id="a1b2-c3", adopted_at=datetime(2026, 11, 1, tzinfo=UTC))
    with pytest.raises(FileExistsError, match="a1b2-c3"):
        store.save(later)
    assert store.load("a1b2-c3") == ADOPTION


@pytest.mark.parametrize("account_id", ["", "../x", "a/b", "a b", "a.b"])
def test_an_account_id_that_is_not_a_plain_token_is_refused(
    tmp_path: Path, account_id: str
) -> None:
    store = JsonAdoptionStore(tmp_path)
    with pytest.raises(ValueError, match="account id"):
        store.load(account_id)
    with pytest.raises(ValueError, match="account id"):
        store.save(Adoption(account_id=account_id, adopted_at=ADOPTION.adopted_at))


def test_a_naive_timestamp_is_refused(tmp_path: Path) -> None:
    naive = Adoption(account_id="a1", adopted_at=datetime(2026, 10, 1, 12, 30))
    with pytest.raises(ValueError, match="UTC offset"):
        JsonAdoptionStore(tmp_path).save(naive)


@pytest.mark.parametrize(
    "body",
    [
        "not json",
        "[]",
        '{"account_id": "a1b2-c3"}',
        '{"account_id": "other", "adopted_at": "2026-10-01T12:30:00+00:00"}',
        '{"account_id": "a1b2-c3", "adopted_at": "2026-10-01T12:30:00"}',
    ],
)
def test_a_malformed_marker_fails_closed(tmp_path: Path, body: str) -> None:
    (tmp_path / "adoption").mkdir()
    (tmp_path / "adoption" / "a1b2-c3.json").write_text(body, encoding="utf-8")
    with pytest.raises(ValueError, match="a1b2-c3.json"):
        JsonAdoptionStore(tmp_path).load("a1b2-c3")
