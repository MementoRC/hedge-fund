"""Breaker reset port: the auditable record of a human re-arming the terminal drawdown latch."""

from __future__ import annotations

from datetime import date, datetime
from typing import Protocol


class BreakerResetStoreError(Exception):
    """A stored reset record that cannot be read back: corrupt, tampered with or mistyped."""


class BreakerResetStore(Protocol):
    """Breaker reset records. Implementations live in adapters/account/."""

    def record(self, day: date, *, recorded_at: datetime) -> None:
        """Persist "breaker reset at ``day``", written at ``recorded_at``; never drops a record."""

    def latest(self) -> date | None:
        """The latest reset date, or None when there is no record.

        Raises BreakerResetStoreError if any record cannot be read back.
        """
