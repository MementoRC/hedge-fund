"""Adoption markers as write-once JSON: ``<root>/adoption/<account id>.json``.

The body is ``{"account_id": ..., "adopted_at": ...}``; the id in it must match the file's.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from hedge_fund.adapters.account._ids import require_account_id
from hedge_fund.adapters.data._atomic import atomic_create
from hedge_fund.domain.account import Adoption

ADOPTION_DIR = "adoption"
_KEYS = frozenset({"account_id", "adopted_at"})


class JsonAdoptionStore:
    """AdoptionStore writing ``<root>/adoption/<account id>.json`` atomically."""

    def __init__(self, root: Path) -> None:
        self._dir = Path(root) / ADOPTION_DIR

    def save(self, adoption: Adoption) -> None:
        """Write the marker; FileExistsError, writing nothing, when the account has one.

        ValueError for an id that is not a plain token or a ``adopted_at`` without a UTC offset.
        """
        path = self._path(adoption.account_id)
        if adoption.adopted_at.utcoffset() is None:
            raise ValueError(f"adopted_at must carry a UTC offset, got {adoption.adopted_at!r}")
        body = json.dumps(
            {"account_id": adoption.account_id, "adopted_at": adoption.adopted_at.isoformat()},
            indent=2,
        )
        try:
            atomic_create(path, lambda tmp: tmp.write_text(body, encoding="utf-8"))
        except FileExistsError as exc:
            raise FileExistsError(f"{path}: this root already adopted the account") from exc

    def load(self, account_id: str) -> Adoption | None:
        """The marker, None when there is none; ValueError naming the file when it is unusable."""
        path = self._path(account_id)
        if not path.is_file():
            return None
        try:
            return _decode(json.loads(path.read_text(encoding="utf-8")), account_id)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path.name}: malformed adoption marker: {exc}") from exc

    def _path(self, account_id: str) -> Path:
        return self._dir / f"{require_account_id(account_id)}.json"


def _decode(payload: Any, account_id: str) -> Adoption:
    if not isinstance(payload, dict) or set(payload) != _KEYS:
        raise ValueError(f"payload must be an object with exactly the keys {sorted(_KEYS)}")
    if payload["account_id"] != account_id:
        raise ValueError(f"it names account {payload['account_id']!r}, not {account_id!r}")
    adopted_at = datetime.fromisoformat(payload["adopted_at"])
    if adopted_at.utcoffset() is None:
        raise ValueError(f"adopted_at must carry a UTC offset, got {payload['adopted_at']!r}")
    return Adoption(account_id=account_id, adopted_at=adopted_at)
