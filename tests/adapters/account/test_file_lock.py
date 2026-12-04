from __future__ import annotations

from pathlib import Path

import pytest

from hedge_fund.adapters.account.file_lock import FileCycleLock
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


def test_creates_the_root(tmp_path: Path) -> None:
    root = tmp_path / "nested" / "data"
    with FileCycleLock(root).hold():
        assert (root / "cycle.lock").exists()
