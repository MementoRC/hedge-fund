"""Edge path of ``redacted``: no mask that is safe."""

from __future__ import annotations

import pytest

from hedge_fund.redaction import redacted


def test_the_text_is_dropped_when_every_mask_would_rebuild_a_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = "targetvalue"
    monkeypatch.setenv("G100_APCA_API_KEY_ID", target)
    for name, value in (("A", "acted>"), ("B", "acted]"), ("C", "ab***"), ("D", "ab##")):
        monkeypatch.setenv(f"G100_APCA_{name}", value)
    text = f"ab{target} ab#{target}"

    assert redacted(text) == ""
