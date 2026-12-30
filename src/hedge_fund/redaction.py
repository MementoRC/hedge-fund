"""Masking of the Alpaca credentials in text that is printed or saved.

Reads ``G100_APCA_*`` / ``APCA_*`` from the environment, so it lives outside ``engine/``. Every
function is total: a credential that cannot be escaped one way is still masked the other ways.
"""

from __future__ import annotations

import functools
import heapq
import json
import os
import re
from collections.abc import Callable, Iterator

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
    lambda s: repr(s.encode("utf-8", "surrogateescape"))[2:-1],
)
_MASKS = (MASK, "[redacted]", "***", "#")


def _quote_forms(body: str) -> set[str]:
    """``body`` with its quotes plain, with ``'`` escaped, and with ``"`` escaped."""
    plain = body.replace("\\'", "'").replace('\\"', '"')
    return {body, plain, plain.replace("'", "\\'"), plain.replace('"', '\\"')}


def _escaped_variants(secret: str) -> set[str]:
    """Every form ``secret`` can take once repr()/ascii()/JSON/unicode-escape has been applied."""
    variants = {secret}
    for build in _BODY_BUILDERS:
        variants |= _quote_forms(build(secret))  # env text: surrogateescape-clean, never raises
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


@functools.lru_cache(maxsize=256)
def _smallest_period(pattern: str) -> int:
    """The smallest ``p`` with ``pattern[i] == pattern[i + p]`` throughout (KMP failure function)."""
    fail = [0] * len(pattern)
    for i in range(1, len(pattern)):
        k = fail[i - 1]
        while k and pattern[i] != pattern[k]:
            k = fail[k - 1]
        fail[i] = k + (pattern[i] == pattern[k])
    return len(pattern) - fail[-1]


def _periodic_end(text: str, start: int, period: int, known: int) -> int:
    """The end of the longest ``period``-periodic stretch of ``text`` from ``start``.

    ``text[start:known]`` is already known to be periodic. Compares slices in doubling steps, then
    bisects, so a long stretch costs a handful of C-speed comparisons.
    """
    size = len(text)
    good, step = known, 64
    while good < size:
        high = min(good + step, size)
        if text[good:high] != text[good - period : high - period]:
            break
        good, step = high, step * 2
    else:
        return size
    while high - good > 1:
        mid = (good + high) // 2
        if text[good:mid] == text[good - period : mid - period]:
            good = mid
        else:
            high = mid
    return good


def _next_hit(text: str, variant: str, at: int) -> tuple[int, int, int] | None:
    """The first hit of ``variant`` from ``at``: ``(start, end, last_start)``.

    A run of hits spaced by the variant's smallest period is one hit (they overlap, so their
    union is one span); the next search starts after the run's last hit, never one char on.
    """
    start = text.find(variant, at)
    if start == -1:
        return None
    size, period = len(variant), _smallest_period(variant)
    if period == size:
        return start, start + size, start
    extra = (_periodic_end(text, start, period, start + size) - start - size) // period
    return start, start + size + extra * period, start + extra * period


def _merged_spans(text: str, variants: list[str]) -> Iterator[tuple[int, int]]:
    """The spans of ``text`` covered by any variant (overlaps included), merged when touching.

    Hits are merged as they are found (a heap of each variant's next hit), never all stored.
    """
    heap: list[tuple[int, int, int, str]] = []
    for variant in variants:
        hit = _next_hit(text, variant, 0)
        if hit is not None:
            heap.append((*hit, variant))
    heapq.heapify(heap)
    current: tuple[int, int] | None = None
    while heap:
        start, end, last, variant = heapq.heappop(heap)
        if current is not None and start <= current[1]:
            current = (current[0], max(end, current[1]))
        else:
            if current is not None:
                yield current
            current = (start, end)
        hit = _next_hit(text, variant, last + 1)
        if hit is not None:
            heapq.heappush(heap, (*hit, variant))
    if current is not None:
        yield current


def _masked_with(text: str, variants: list[str], mask: str) -> str:
    pieces: list[str] = []
    pos = 0
    for start, end in _merged_spans(text, variants):
        pieces += [text[pos:start], mask]
        pos = end
    pieces.append(text[pos:])
    return "".join(pieces)


def redacted(text: str) -> str:
    """``text`` with every set credential, raw or escaped, replaced by one ``<redacted>`` per run.

    The mask must not hold or rebuild a credential with its neighbours: another mask is tried
    then, and if none is safe the whole text is dropped.
    """
    plain = str.__str__(text)  # an exact str: a subclass override is never called
    variants = _secret_variants()
    for mask in _MASKS:
        out = _masked_with(plain, variants, mask)
        if not any(variant in out for variant in variants):
            return out
    return ""


def json_safe(text: str) -> str:
    """``text`` redacted, or wholly masked if its JSON string form still holds a credential.

    The form is ``json.dumps(..., ensure_ascii=False)``, as the report writer emits it. JSON
    escaping can rebuild a credential from text that held none; the masks are tried in turn
    and the empty string, which encodes to nothing, is the last resort.
    """
    # a lone surrogate would not encode as UTF-8: spell it out as text
    plain = redacted(str.__str__(text).encode("utf-8", "backslashreplace").decode("utf-8"))
    variants = _secret_variants()
    return next(
        candidate
        for candidate in (plain, *_MASKS, "")
        if not any(v in json.dumps(candidate, ensure_ascii=False)[1:-1] for v in variants)
    )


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
