"""Breaker reset records as JSON files, one per human reset: an append-only audit trail.

``<root>/breaker/<reset date>_<HHMMSSffffff>.json`` holds ``{"reset_at": ..., "recorded_at": ...}``;
the time in the name is ``recorded_at`` in UTC. The cycle replays NAV only from the latest
reset date onward (``engine.account.since_reset``).
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from hedge_fund.adapters.data._atomic import atomic_create
from hedge_fund.ports.breaker import BreakerResetStoreError

BREAKER_DIR = "breaker"
_KEYS = frozenset({"reset_at", "recorded_at"})


class JsonBreakerResetStore:
    """BreakerResetStore writing ``<root>/breaker/<reset date>_<recorded_at UTC>.json``."""

    def __init__(self, root: Path) -> None:
        self._dir = Path(root) / BREAKER_DIR

    def record(self, day: date, *, recorded_at: datetime) -> None:
        """Write atomically; ``recorded_at`` must carry a UTC offset (ValueError otherwise).

        FileExistsError, writing nothing, if the same instant was already recorded.
        """
        if recorded_at.utcoffset() is None:
            raise ValueError(f"recorded_at must carry a UTC offset, got {recorded_at!r}")
        stamp = recorded_at.astimezone(UTC).strftime("%H%M%S%f")
        body = json.dumps(
            {"reset_at": day.isoformat(), "recorded_at": recorded_at.isoformat()}, indent=2
        )
        path = self._dir / f"{day.isoformat()}_{stamp}.json"
        atomic_create(path, lambda tmp: tmp.write_text(body, encoding="utf-8"))

    def latest(self) -> date | None:
        """The greatest ``reset_at``, or None when the directory is missing or empty.

        Raises BreakerResetStoreError naming the file when it cannot be read or parsed, its
        keys or types are wrong, or its date does not match its name.
        """
        if not self._dir.is_dir():
            return None
        days = [_load(path) for path in sorted(self._dir.glob("*.json"))]
        return max(days, default=None)


def _load(path: Path) -> date:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        day = _day(payload)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise BreakerResetStoreError(f"{path.name}: malformed reset record: {exc}") from exc
    if path.stem.partition("_")[0] != day.isoformat():
        raise BreakerResetStoreError(
            f"{path.name}: date mismatch, name has {path.stem.partition('_')[0]!r}, "
            f"file has {day.isoformat()!r}"
        )
    return day


def _day(payload: Any) -> date:
    if not isinstance(payload, dict) or set(payload) != _KEYS:
        raise ValueError(f"payload must be an object with exactly the keys {sorted(_KEYS)}")
    recorded_at = datetime.fromisoformat(payload["recorded_at"])
    if recorded_at.utcoffset() is None:
        raise ValueError(f"recorded_at must carry a UTC offset, got {payload['recorded_at']!r}")
    return date.fromisoformat(payload["reset_at"])
