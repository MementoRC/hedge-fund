"""The broker's account id as a file name: a plain token, never a path."""

from __future__ import annotations

import re

_PLAIN = re.compile(r"[A-Za-z0-9_-]+")


def require_account_id(account_id: str) -> str:
    """``account_id`` itself, or ValueError unless it is letters, digits, ``_`` and ``-``."""
    if _PLAIN.fullmatch(account_id) is None:
        raise ValueError(f"account id {account_id!r} is not a plain token ([A-Za-z0-9_-]+)")
    return account_id
