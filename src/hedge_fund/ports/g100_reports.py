"""G100 report port: keep every run's report, write-once, and hand them all back."""

from __future__ import annotations

from typing import Protocol

from hedge_fund.domain.g100 import G100Report


class G100ReportStore(Protocol):
    """G100 run reports. Implementations live in adapters/g100/."""

    def save(self, report: G100Report) -> None:
        """Persist ``report``; never overwrites a stored one (FileExistsError)."""

    def save_intent(self, report: G100Report) -> None:
        """Persist ``report`` as an intent, written before any order is sent.

        Same name stem as ``save`` would use; FileExistsError if one exists.
        """

    def discard_intent(self, report: G100Report) -> None:
        """Remove ``report``'s intent; a missing one is fine."""

    def load_all(self) -> tuple[G100Report, ...]:
        """Every stored report by ``started_at``, an intent only when its final report is
        absent; ValueError naming an unreadable one."""
