from __future__ import annotations

from pathlib import Path

import pytest

from hedge_fund.adapters.account.file_lock import FileCycleLock, account_lock
from hedge_fund.ports.lock import CycleLockedError


def test_second_holder_is_refused_without_waiting(tmp_path: Path) -> None:
    first, second = FileCycleLock(tmp_path), FileCycleLock(tmp_path)
    with first.hold(), pytest.raises(CycleLockedError), second.hold():
        pass


def test_lock_is_released_after_the_block(tmp_path: Path) -> None:
    lock = FileCycleLock(tmp_path)
    with lock.hold():
        pass
    with FileCycleLock(tmp_path).hold():
        pass


def test_lock_is_released_after_an_exception(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="boom"), FileCycleLock(tmp_path).hold():
        raise ValueError("boom")
    with FileCycleLock(tmp_path).hold():
        pass


def test_a_named_lock_is_a_file_of_that_name_and_excludes_by_name(tmp_path: Path) -> None:
    first, same, other = (
        FileCycleLock(tmp_path, name="a1.lock"),
        FileCycleLock(tmp_path, name="a1.lock"),
        FileCycleLock(tmp_path, name="a2.lock"),
    )
    with first.hold():
        assert (tmp_path / "a1.lock").exists()
        with other.hold():
            pass
        with pytest.raises(CycleLockedError), same.hold():
            pass


def test_the_account_lock_is_one_file_per_account_under_the_given_directory(
    tmp_path: Path,
) -> None:
    locks = account_lock(tmp_path / "locks")
    with locks("acct-1").hold():
        assert (tmp_path / "locks" / "acct-1.lock").exists()
        with locks("acct-2").hold():
            pass
        with pytest.raises(CycleLockedError), account_lock(tmp_path / "locks")("acct-1").hold():
            pass


@pytest.mark.parametrize("account_id", ["", "../x", "a/b", "a b"])
def test_the_account_lock_refuses_an_id_that_is_not_a_plain_token(
    tmp_path: Path, account_id: str
) -> None:
    with pytest.raises(ValueError, match="account id"):
        account_lock(tmp_path)(account_id)


def test_creates_the_root(tmp_path: Path) -> None:
    root = tmp_path / "nested" / "data"
    with FileCycleLock(root).hold():
        assert (root / "cycle.lock").exists()
