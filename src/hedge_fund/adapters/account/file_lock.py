"""File-backed cycle lock: a non-blocking ``flock`` on ``<root>/cycle.lock``."""

from __future__ import annotations

import fcntl
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from hedge_fund.ports.lock import CycleLockedError

LOCK_FILE = "cycle.lock"


class FileCycleLock:
    """CycleLock over ``fcntl.flock``; the OS drops it if the process dies."""

    def __init__(self, root: Path) -> None:
        self.path = root / LOCK_FILE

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
