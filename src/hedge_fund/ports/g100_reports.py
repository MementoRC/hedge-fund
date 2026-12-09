"""G100 report port: keep every run's report, write-once, and hand them all back."""

from __future__ import annotations

from typing import Protocol

from hedge_fund.domain.g100 import G100Report


class G100ReportStore(Protocol):
    """G100 run reports. Implementations live in adapters/g100/."""

    def save(self, report: G100Report) -> None:
        """Persist ``report``; never overwrites a stored one (FileExistsError)."""

    def load_all(self) -> tuple[G100Report, ...]:
        """Every stored report by ``started_at``; ValueError naming an unreadable one."""
