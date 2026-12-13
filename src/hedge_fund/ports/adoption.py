"""Adoption port: the record that a root took over a broker account with a prior history."""

from __future__ import annotations

from typing import Protocol

from hedge_fund.domain.account import Adoption


class AdoptionStore(Protocol):
    """Adoption markers, one per account. Implementations live in adapters/account/."""

    def load(self, account_id: str) -> Adoption | None:
        """The marker for ``account_id``, or None. ValueError when a stored one is unusable."""

    def save(self, adoption: Adoption) -> None:
        """Persist ``adoption``; never overwrites a stored one (FileExistsError)."""
