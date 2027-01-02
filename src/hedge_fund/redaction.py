"""Masking of the Alpaca credentials in text that is printed or saved.

Reads ``G100_APCA_*`` (or the env var names the caller passes) from the environment, never the
stock ``APCA_*``, so it lives outside ``engine/``. Every function is total: a credential that
cannot be escaped one way is still masked the other ways.
"""

from __future__ import annotations

import functools
import heapq
import json
import os
import re
from collections.abc import Callable, Iterable, Iterator

_G100_ENV_PREFIX = "G100_APCA_"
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
    lambda s: written_form(s),
)
_MASKS = (MASK, "[redacted]", "***", "#")
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")
_ANSI = re.compile(r"\x1b\[[;?0-9]*[a-zA-Z]")  # what Click strips from printed text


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
        except UnicodeError:  # a form this text cannot take (a lone high surrogate): skip it
            continue
    return variants


def g100_credential_names() -> list[str]:
    """The ``G100_APCA_*`` names set in the environment. Names only: no value is read."""
    return [name for name in os.environ if name.startswith(_G100_ENV_PREFIX)]


def _secret_variants(names: Iterable[str] | None = None) -> list[str]:
    """Every raw and escaped form of the credentials in the env vars ``names``, in a fixed order.

    ``names`` defaults to the ``G100_APCA_*`` names; a name that is not set is skipped. Only
    these names are read, so the stock ``APCA_*`` secret is never touched unless named.
    """
    chosen = g100_credential_names() if names is None else names
    values = (os.environ.get(name) for name in chosen)
    return _variants_of(value for value in values if value is not None)


def _variants_of(values: Iterable[str]) -> list[str]:
    """Every raw and escaped form of the secrets ``values`` (those of 4+ chars), in a fixed order."""
    found: set[str] = set()
    for value in values:
        for base in {value, value.strip()}:
            if len(base.strip()) >= _MIN_SECRET_LENGTH:
                found |= _escaped_variants(base)
    return sorted(found)


def holds_secret(text: str, secrets: Iterable[str]) -> bool:
    """Whether ``text``, or a form of it that output, a report or a snapshot makes, holds one of
    the explicit ``secrets``, raw or escaped. No env is read."""
    return _leaks(text, _variants_of(secrets), ascii_json=True)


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


def _holds_any(text: str, variants: list[str]) -> bool:
    return any(variant in text for variant in variants)


def _views(text: str, *, ascii_json: bool) -> tuple[str, ...]:
    """``text`` and every form downstream code makes of it: printed with its ANSI codes
    stripped, shown by ``repr`` / ``ascii`` in a diagnostic (a BEL then ``PAYLOAD`` reads
    ``\\x07PAYLOAD``), written as UTF-8 JSON, and (for an id or a symbol that a snapshot or fill
    file stores) as ASCII JSON; the quotes of JSON, ``repr`` and ``ascii`` are not part of any view."""
    views = (
        text,
        _ANSI.sub("", text),
        repr(text)[1:-1],
        ascii(text)[1:-1],
        written_form(text),
    )
    return (*views, json.dumps(text)[1:-1]) if ascii_json else views


def _leaks(text: str, variants: list[str], *, ascii_json: bool = False) -> bool:
    """Whether ``text`` or any of its views holds a variant."""
    return any(_holds_any(view, variants) for view in _views(text, ascii_json=ascii_json))


def _safe_text(text: str, variants: list[str], *, ascii_json: bool = False) -> str:
    """``text``, or the first fallback mask (else ``""``) when a view of ``text`` holds a variant."""
    return next(
        (
            candidate
            for candidate in (text, *_MASKS)
            if not _leaks(candidate, variants, ascii_json=ascii_json)
        ),
        "",
    )


def _redact(plain: str, variants: list[str]) -> str:
    for mask in _MASKS:
        out = _masked_with(plain, variants, mask)
        if not _holds_any(out, variants):
            return out
    return ""


def redacted(text: str, names: Iterable[str] | None = None) -> str:
    """``text`` with every set credential, raw or escaped, replaced by one ``<redacted>`` per run.

    The credentials are those of the env vars ``names`` (default: the ``G100_APCA_*`` ones).
    The mask must not hold or rebuild a credential with its neighbours: another mask is tried
    then, and if none is safe the whole text is dropped.
    """
    # an exact str: a subclass override is never called
    return _redact(str.__str__(text), _secret_variants(names))


def json_safe(text: str, names: Iterable[str] | None = None) -> str:
    """``text`` redacted, or wholly masked if its JSON string still holds a credential.

    Redaction runs on the raw text (a lone surrogate may be part of a credential), then lone
    surrogates are spelled out so the text encodes as UTF-8. The string is checked as written
    (UTF-8 and ASCII JSON, ANSI-stripped too), without JSON's own quotes, once per candidate:
    escaping can rebuild a credential from text that held none, so the masks are tried in turn
    and the empty string is the last resort.
    """
    variants = _secret_variants(names)
    plain = _redact(str.__str__(text), variants)
    plain = plain.encode("utf-8", "backslashreplace").decode("utf-8")
    return _safe_text(plain, variants)


def one_line(text: str) -> str:
    """``text`` with every control character, Unicode line separator and lone surrogate escaped.

    The result is one printable line (``\\n``, ``\\x1b``, ``\\u2028``, ``\\ud800``).
    """
    return re.sub(
        r"[\x00-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]",
        lambda m: m.group().encode("unicode_escape").decode(),
        text,
    )


def safe_line(text: str, names: Iterable[str] | None = None) -> str:
    """One printable line with no credential: the escaping cannot rebuild what was masked."""
    names = None if names is None else tuple(names)  # a one-shot iterable serves both passes
    return redacted(one_line(redacted(text, names)), names)


def safe_lines(text: str, names: Iterable[str] | None = None) -> str:
    """Several printable lines with no credential: masked as a whole before the lines are split,
    so a credential holding a newline is found, then each line is escaped and the join re-checked."""
    names = None if names is None else tuple(names)
    lines = redacted(text, names).split("\n")
    return redacted("\n".join(one_line(line) for line in lines), names)


def written_form(text: str) -> str:
    """``text`` as the JSON report files hold it, without the string's own quotes.

    Non-ASCII stays raw (``ensure_ascii=False``) and a lone surrogate is spelled ``\\udXXX``: the
    one encoding both the pre-save checks and the report writer use.
    """
    return _LONE_SURROGATE.sub(
        lambda m: f"\\u{ord(m.group()):04x}", json.dumps(text, ensure_ascii=False)[1:-1]
    )


def spells_credential(text: str, extra: Iterable[str] = ()) -> bool:
    """Whether ``text``, raw or as the report writes it, holds a ``G100_APCA_*`` value or an ``extra``."""
    return _leaks(text, sorted({*_secret_variants(), *_variants_of(extra)}), ascii_json=True)


def mask_secrets(text: str, secrets: Iterable[str]) -> str:
    """``text`` with the explicit ``secrets``, raw or escaped, masked; wholly masked when output
    or JSON (UTF-8 or ASCII) would rebuild one from it. No env is read, and it never raises."""
    variants = _variants_of(secrets)
    return _safe_text(_redact(str.__str__(text), variants), variants, ascii_json=True)


def builds_credential(raw: str, written: str, names: Iterable[str] | None = None) -> bool:
    """Whether ``written`` holds a set credential, raw or escaped, that ``raw`` does not.

    Decided per credential: one that ``raw`` holds never hides another that only ``written`` does.
    """
    chosen = g100_credential_names() if names is None else names
    values = [value for value in (os.environ.get(name) for name in chosen) if value is not None]
    return any(
        _holds_any(written, group) and not _holds_any(raw, group)
        for group in (_variants_of([value]) for value in values)
    )


def safe_str(exc: BaseException | None) -> str:
    """``str(exc)`` as an exact ``str``; a hostile ``__str__`` yields ``<unprintable>``."""
    try:
        return str.__str__(str(exc))
    except KeyboardInterrupt:
        raise
    except BaseException:  # noqa: BLE001  # a __str__ may raise even SystemExit
        return "<unprintable>"


def exception_chain(exc: BaseException | None) -> Iterator[BaseException]:
    """``exc`` and everything it chains to through ``__cause__`` and ``__context__``, each once
    (a chain may loop back on itself)."""
    seen: set[int] = set()
    pending = [exc]
    while pending:
        link = pending.pop()
        if link is None or id(link) in seen:
            continue
        seen.add(id(link))
        yield link
        pending += [link.__context__, link.__cause__]


def describe_cause(exc: BaseException | None) -> str:
    """``Type: str(exc)`` and its notes, as an exact ``str``; a hostile one is ``<unprintable>``."""
    try:
        name = str.__str__(type(exc).__name__)
        notes = "".join(f"\n{str.__str__(str(note))}" for note in getattr(exc, "__notes__", ()))
        return f"{name}: {str.__str__(str(exc))}{notes}"
    except KeyboardInterrupt:
        raise
    except BaseException:  # noqa: BLE001  # a __str__ may raise even SystemExit
        return "<unprintable>"
