"""Masking of the Alpaca credentials in text that is printed or saved.

Reads ``G100_APCA_*`` / ``APCA_*`` from the environment, so it lives outside ``engine/``. Every
function is total: a credential that cannot be escaped one way is still masked the other ways.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable

_APCA_ENV_PREFIXES = ("G100_APCA_", "APCA_")
_MIN_SECRET_LENGTH = 4
MASK = "<redacted>"

_BODY_BUILDERS: tuple[Callable[[str], str], ...] = (
    lambda s: repr(s)[1:-1],
    lambda s: ascii(s)[1:-1],
    lambda s: s.encode("unicode_escape").decode("ascii"),
    lambda s: s.encode("ascii", "backslashreplace").decode("ascii"),
    lambda s: json.dumps(s)[1:-1],
    lambda s: json.dumps(s, ensure_ascii=False)[1:-1],
    lambda s: repr(s.encode("utf-8"))[2:-1],
)


def _quote_forms(body: str) -> set[str]:
    """``body`` with its quotes plain, with ``'`` escaped, and with ``"`` escaped."""
    plain = body.replace("\\'", "'").replace('\\"', '"')
    return {body, plain, plain.replace("'", "\\'"), plain.replace('"', '\\"')}


def _escaped_variants(secret: str) -> set[str]:
    """Every form ``secret`` can take once repr()/ascii()/JSON/unicode-escape has been applied."""
    variants = {secret}
    for build in _BODY_BUILDERS:
        try:
            variants |= _quote_forms(build(secret))
        except Exception:  # noqa: BLE001, S112  # one unencodable form must not stop the rest
            continue
    return variants


def _secret_variants() -> list[str]:
    """Every raw and escaped form of every set credential, in a fixed order."""
    found: set[str] = set()
    for name, value in os.environ.items():
        if not name.startswith(_APCA_ENV_PREFIXES):
            continue
        for base in {value, value.strip()}:
            if len(base.strip()) >= _MIN_SECRET_LENGTH:
                found |= _escaped_variants(base)
    return sorted(found)


def _merged_spans(text: str, variants: list[str]) -> list[tuple[int, int]]:
    """The spans of ``text`` covered by any variant (overlaps included), merged when touching."""
    spans: list[tuple[int, int]] = []
    for variant in variants:
        at = text.find(variant)
        while at != -1:
            spans.append((at, at + len(variant)))
            at = text.find(variant, at + 1)
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def redacted(text: str) -> str:
    """``text`` with every set credential, raw or escaped, replaced by one ``<redacted>`` per run."""
    pieces: list[str] = []
    pos = 0
    for start, end in _merged_spans(text, _secret_variants()):
        pieces += [text[pos:start], MASK]
        pos = end
    return "".join([*pieces, text[pos:]])


def one_line(text: str) -> str:
    """``text`` with every control character, Unicode line separator and lone surrogate escaped.

    The result is one printable line (``\\n``, ``\\x1b``, ``\\u2028``, ``\\ud800``).
    """
    return re.sub(
        r"[\x00-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]",
        lambda m: m.group().encode("unicode_escape").decode(),
        text,
    )


def safe_line(text: str) -> str:
    """One printable line with no credential: the escaping cannot rebuild what was masked."""
    return redacted(one_line(redacted(text)))


def describe_cause(exc: BaseException | None) -> str:
    """``Type: str(exc)`` as an exact ``str``; a hostile ``__str__`` yields ``<unprintable>``."""
    try:
        name = str.__str__(type(exc).__name__)
        return f"{name}: {str.__str__(str(exc))}"
    except KeyboardInterrupt:
        raise
    except BaseException:  # noqa: BLE001  # a __str__ may raise even SystemExit
        return "<unprintable>"
