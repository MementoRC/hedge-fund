"""File-backed cycle lock: a non-blocking ``flock`` on ``<root>/cycle.lock``, or on one file
per broker account (``account_lock``) so every data root on that account excludes the others.
"""

from __future__ import annotations

import fcntl
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from hedge_fund.adapters.account._ids import require_account_id
from hedge_fund.ports.lock import AccountLock, CycleLockedError

LOCK_FILE = "cycle.lock"


class FileCycleLock:
    """CycleLock over ``fcntl.flock``; the OS drops it if the process dies."""

    def __init__(self, root: Path, name: str = LOCK_FILE) -> None:
        self.path = root / name

    @contextmanager
    def hold(self) -> Iterator[None]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise CycleLockedError(
                    f"another live cycle holds {self.path}; not waiting, nothing submitted"
                ) from exc
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


def account_lock(directory: Path) -> AccountLock:
    """The lock factory for one broker account: ``<directory>/<account id>.lock``.

    The factory raises ValueError for an id that is not a plain token.
    """

    def lock_for(account_id: str) -> FileCycleLock:
        return FileCycleLock(directory, name=f"{require_account_id(account_id)}.lock")

    return lock_for
