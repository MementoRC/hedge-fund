"""Cycle report port: keep one audit report per pipeline cycle and read them all back."""

from __future__ import annotations

from typing import Protocol

from hedge_fund.domain.cycle import CycleReport
from hedge_fund.domain.ledger import ReportLoad


class CycleReportStore(Protocol):
    """Cycle report storage. Implementations live in adapters/cycle/."""

    def save(self, report: CycleReport) -> None:
        """Persist ``report``; never overwrites a stored one. Raises (any Exception) on failure."""

    def save_intent(self, report: CycleReport) -> None:
        """Persist ``report`` as an intent, written before any order is sent.

        Same name stem as ``save`` would use; FileExistsError, writing nothing, if the final
        report or an intent of that name exists.
        """

    def discard_intent(self, report: CycleReport) -> None:
        """Remove ``report``'s intent; a missing one is fine."""

    def load_all(self) -> ReportLoad:
        """Every stored report that decodes, sorted by ``started_at``, plus the stored files
        that do not (name -> ``"<ExceptionType>: <message>"``); one bad file never raises.
        An intent is included only while its final report is absent.
        """
