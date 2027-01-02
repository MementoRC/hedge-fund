"""redaction.redacted: Codex round-6 findings (mask rebuild, memory, surrogates, hostile str)."""

from __future__ import annotations

import json
import re
import time
import tracemalloc
from typing import Any

import pytest

from hedge_fund.redaction import (
    _secret_variants,
    holds_secret,
    json_safe,
    mask_secrets,
    redacted,
    safe_line,
    safe_str,
    spells_credential,
)


def test_r9_safe_line_masks_a_credential_the_escaping_rebuilds_with_one_shot_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "foo\\nbar")  # backslash, n: 8 chars

    line = safe_line("x foo\nbar y", (name for name in ["G100_APCA_API_SECRET_KEY"]))

    assert "foo\\nbar" not in line
    assert line == "x <redacted> y"


def test_r6_mask_does_not_rebuild_another_configured_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("G100_APCA_API_KEY_ID", "sekret-one")
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "acted>")

    out = redacted("key=sekret-one")

    assert "sekret-one" not in out
    assert "acted>" not in out


def test_r6_mask_prefix_value_is_not_rebuilt_across_the_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("G100_APCA_API_KEY_ID", "sekret-one")
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "x<red")

    out = redacted("x" + "sekret-one")

    assert "x<red" not in out
    assert "sekret-one" not in out


def test_r6_long_self_overlapping_text_is_redacted_in_bounded_time_and_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "aaaa")
    text = "a" * 1_000_000

    started = time.monotonic()
    out = redacted(text)
    elapsed = time.monotonic() - started
    tracemalloc.start()  # tracing slows code several-fold: memory is measured in its own call
    try:
        redacted(text)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert "aaaa" not in out
    assert elapsed < 5
    assert peak < 20_000_000, f"peak {peak} bytes: every overlapping hit was stored"


def test_r7_long_self_overlapping_credential_is_redacted_in_linear_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "a" * 4000)
    text = "a" * 1_000_000

    started = time.monotonic()
    out = redacted(text)
    elapsed = time.monotonic() - started

    assert out == "<redacted>"
    assert elapsed < 2, f"{elapsed:.1f}s: overlapping hits are rescanned one char at a time"


@pytest.mark.parametrize(
    ("secret", "text"),
    [
        ("abab", "ab" * 300 + "x" + "ab" * 3),
        ("abab", "x" + "ab" * 300),
        ("abab", "ab" * 300 + "a"),
        ("aabaa", "aabaabaabaa" * 40 + "z" + "aabaa"),
        ("aabaa", "aabaaab" * 50),
    ],
    ids=["run-then-break", "run-to-end", "run-then-partial", "border-chain", "near-miss"],
)
def test_r7_overlapping_runs_are_masked_exactly_as_a_one_char_scan_would(
    monkeypatch: pytest.MonkeyPatch, secret: str, text: str
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)

    assert redacted(text) == _reference(text, secret)


def _reference(text: str, secret: str) -> str:
    """A naive one-char-at-a-time scan: the union of every occurrence, one mask per run."""
    covered = [False] * len(text)
    for at in range(len(text)):
        if text.startswith(secret, at):
            covered[at : at + len(secret)] = [True] * len(secret)
    out: list[str] = []
    for i, flag in enumerate(covered):
        if flag and (i == 0 or not covered[i - 1]):
            out.append("<redacted>")
        elif not flag:
            out.append(text[i])
    return "".join(out)


def test_r6_long_repeated_secret_is_redacted_in_bounded_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "s3cr3t-value"
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)
    text = (secret + " ") * 200_000

    tracemalloc.start()
    try:
        out = redacted(text)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert secret not in out
    assert peak < 20_000_000, f"peak {peak} bytes"


def test_r6_surrogate_escaped_credential_byte_form_is_masked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "pa\udcffss-word"
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)
    byte_form = repr(secret.encode("utf-8", "surrogateescape"))[2:-1]

    out = redacted(f"echo {byte_form} done")

    assert byte_form not in out


class _Hostile(str):
    def find(self, *args: object) -> int:  # type: ignore[override]
        raise SystemExit(1)

    def __contains__(self, item: object) -> bool:
        raise SystemExit(1)

    def __getitem__(self, item: object) -> str:  # type: ignore[override]
        raise SystemExit(1)

    def __iter__(self):  # type: ignore[no-untyped-def]
        raise SystemExit(1)


def test_r6_hostile_str_subclass_does_not_escape_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "hunter2-secret"
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)

    try:
        out = redacted(_Hostile(f"leak {secret}"))
    except SystemExit:
        pytest.fail("SystemExit escaped redacted()")

    assert type(out) is str
    assert secret not in out


def test_r8_a_credential_with_a_surrogate_and_a_newline_does_not_survive_json_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "caf\u00e9\udcffline\nend"
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)

    out = json_safe(f"rejected key {secret} twice")

    written = json.dumps(out, ensure_ascii=False)[1:-1]
    for variant in _secret_variants():
        assert variant not in out
        assert variant not in written
    assert out == "rejected key <redacted> twice"  # masked whole, not left half-escaped


def test_r8_a_credential_with_a_surrogate_does_not_survive_redacted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "caf\u00e9\udcffline\nend"
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)

    out = redacted(f"rejected key {secret} twice")

    for variant in _secret_variants():
        assert variant not in out


def test_r13_a_credential_with_non_ascii_a_control_and_a_surrogate_is_caught_in_its_report_spelling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "ab\u00e9\x01\udc80"
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", secret)
    spelled = "ab\u00e9\\u0001\\udc80"

    assert spells_credential(f"x{spelled}y")
    assert spelled not in mask_secrets(f"x{spelled}y", [secret])
    assert spelled not in json_safe(f"x{spelled}y")


def test_r13_a_symbol_the_ascii_json_spells_as_the_credential_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "\\u00e9x")  # literal backslash-u

    assert spells_credential("\u00e9x")
    assert holds_secret("\u00e9x", ["\\u00e9x"])


def test_r13_explicit_secrets_with_a_lone_high_surrogate_never_raise() -> None:
    assert mask_secrets("hello", ["abc\ud800x"]) == "hello"
    assert mask_secrets("a abc\ud800x b", ["abc\ud800x"]) == "a <redacted> b"


def test_r13_mask_secrets_drops_a_text_the_ansi_strip_would_rebuild() -> None:
    out = mask_secrets("bad test-\x1b[0msecret", ["test-secret"])

    assert "test-secret" not in re.sub(r"\x1b\[[;?0-9]*[a-zA-Z]", "", out)


def test_r13_safe_str_is_unprintable_for_a_hostile_str_but_lets_ctrl_c_through() -> None:
    class _ExitsError(Exception):
        def __str__(self) -> str:
            raise SystemExit(1)

    class _InterruptsError(Exception):
        def __str__(self) -> str:
            raise KeyboardInterrupt

    assert safe_str(_ExitsError()) == "<unprintable>"
    assert safe_str(ValueError("plain")) == "plain"
    with pytest.raises(KeyboardInterrupt):
        safe_str(_InterruptsError())


def test_r13_json_safe_ignores_the_quotes_of_the_json_string(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", '"okay"')

    assert json_safe("okay") == "okay"
    assert json_safe('say "okay"') == "say <redacted>"


def test_r13_json_safe_never_raises_when_quote_variants_rule_out_every_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "a\"'b")
    monkeypatch.setenv("G100_APCA_MASK_0", "<redacted>")  # the first two masks are credentials
    monkeypatch.setenv("G100_APCA_MASK_1", "[redacted]")  # themselves, so each one collides

    assert json_safe("plain") == "plain"
    assert json_safe("a\"'b") == "***"  # the next safe mask, not the first or the empty string


def test_r14_mask_secrets_drops_a_text_the_ascii_json_would_rebuild() -> None:
    out = mask_secrets("bad \u00e9x", ["\\u00e9x"])

    assert "\\u00e9x" not in json.dumps(out)


def test_r15_a_text_whose_repr_spells_the_credential_is_caught() -> None:
    assert holds_secret("\x07PAYLOAD", ["x07PAYLOAD"])
    assert holds_secret("\u00e9", ["\\xe9"])
    assert not holds_secret("\x07OTHER", ["x07PAYLOAD"])


def test_r15_the_exception_chain_follows_cause_and_context_once_each() -> None:
    from hedge_fund.redaction import exception_chain

    root = ValueError("a")
    cause, context = KeyError("b"), KeyError("c")
    root.__cause__, root.__context__ = cause, context
    cause.__context__ = root

    assert list(exception_chain(root)) == [root, cause, context]
    assert list(exception_chain(None)) == []


def test_r14_safe_lines_masks_a_credential_holding_a_newline_before_splitting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hedge_fund.redaction import safe_lines

    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", "abc\ndef")

    assert safe_lines("x abc\ndef y\nnext\x1b") == "x <redacted> y\nnext\\x1b"


def test_r8_json_safe_encodes_each_diagnostic_a_bounded_number_of_times(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for index in range(30):
        monkeypatch.setenv(f"G100_APCA_KEY_{index}", f"credential-number-{index}-\u00e9'\"")
    diagnostic = "a benign diagnostic with no credential"
    calls: list[int] = []
    real_dumps = json.dumps

    def counting(obj: Any, *args: Any, **kwargs: Any) -> str:
        if obj == diagnostic:
            calls.append(1)
        return real_dumps(obj, *args, **kwargs)

    monkeypatch.setattr(json, "dumps", counting)

    assert json_safe(diagnostic) == diagnostic

    assert 0 < len(calls) <= 3, f"{len(calls)} encodings for {len(_secret_variants())} variants"
