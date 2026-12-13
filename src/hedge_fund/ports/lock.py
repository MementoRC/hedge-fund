"""Cycle lock port: one live cycle at a time, so no two cycles trade on a stale account read."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Protocol


class CycleLockedError(RuntimeError):
    """Another live cycle holds the lock; this one must not wait or trade."""


class CycleLock(Protocol):
    """Exclusive, non-blocking lock. Implementations live in adapters/account/."""

    def hold(self) -> AbstractContextManager[None]:
        """Take the lock for the ``with`` block and release it on every exit path.

        Raises CycleLockedError at once when it is already held.
        """


AccountLock = Callable[[str], CycleLock]
"""A lock for one broker account id: every data root on that account shares it."""
