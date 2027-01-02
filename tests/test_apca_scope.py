"""The G100 redaction scope: G100_APCA_* only. A G100 run never reads the stock APCA_* secret."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from hedge_fund.adapters.broker.alpaca import AlpacaPaperBroker
from hedge_fund.adapters.g100 import JsonG100ReportStore
from hedge_fund.domain.execution import OrderRequest, SubmitStatus
from hedge_fund.redaction import json_safe, redacted, safe_line
from tests.g100_factories import leg, report

STOCK_NAME = "APCA_API_SECRET_KEY"
STOCK_SECRET = "stock-secret-value"  # noqa: S105  # nosec B105 (fake test key)
G100_SECRET = "g100-secret-value"  # noqa: S105  # nosec B105 (fake test key)


class _RecordingEnviron(dict[str, str]):
    """An environ that remembers every name whose value was read."""

    def __init__(self, data: dict[str, str]) -> None:
        super().__init__(data)
        self.reads: list[str] = []

    def __getitem__(self, key: str) -> str:
        self.reads.append(key)
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        self.reads.append(key)
        return super().get(key, default)

    def items(self) -> Any:
        self.reads.extend(self)
        return super().items()

    def values(self) -> Any:
        self.reads.extend(self)
        return super().values()


@pytest.fixture
def environ(monkeypatch: pytest.MonkeyPatch) -> _RecordingEnviron:
    monkeypatch.setenv(STOCK_NAME, STOCK_SECRET)
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", G100_SECRET)
    recording = _RecordingEnviron(dict(os.environ))
    monkeypatch.setattr(os, "environ", recording)
    return recording


def test_apca_scope_redacted_masks_the_g100_value_without_reading_the_stock_one(
    environ: _RecordingEnviron,
) -> None:
    assert redacted(f"a {G100_SECRET} b") == "a <redacted> b"
    assert json_safe(f"a {G100_SECRET} b") == "a <redacted> b"
    assert safe_line(f"a {G100_SECRET} b") == "a <redacted> b"

    assert STOCK_NAME not in environ.reads


def test_apca_scope_a_g100_report_save_never_reads_the_stock_secret(
    tmp_path: Path, environ: _RecordingEnviron
) -> None:
    store = JsonG100ReportStore(tmp_path)

    store.save(report(error=f"RuntimeError: rejected {G100_SECRET}"))

    [path] = (tmp_path / "runs").glob("*.json")
    assert G100_SECRET not in path.read_text(encoding="utf-8")
    assert STOCK_NAME not in environ.reads


def test_apca_scope_a_g100_intent_save_never_reads_the_stock_secret(
    tmp_path: Path, environ: _RecordingEnviron
) -> None:
    store = JsonG100ReportStore(tmp_path)

    store.save_intent(
        report(orders=(leg("SPY", SubmitStatus.REJECTED),), error=f"rejected {G100_SECRET}")
    )

    [path] = (tmp_path / "runs").glob("*.json")
    assert G100_SECRET not in path.read_text(encoding="utf-8")
    assert STOCK_NAME not in environ.reads


def test_apca_scope_explicit_names_are_the_only_ones_read(environ: _RecordingEnviron) -> None:
    text = f"{STOCK_SECRET} and {G100_SECRET}"

    assert redacted(text, [STOCK_NAME, "APCA_NOT_SET"]) == f"<redacted> and {G100_SECRET}"
    assert json_safe(text, [STOCK_NAME]) == f"<redacted> and {G100_SECRET}"
    assert safe_line(text, [STOCK_NAME]) == f"<redacted> and {G100_SECRET}"
    assert "G100_APCA_API_SECRET_KEY" not in environ.reads


class _StrictEnviron(dict[str, str]):
    """An environ that records any path by which a stock APCA_* name or value is exposed."""

    def __init__(self, data: dict[str, str]) -> None:
        super().__init__(data)
        self.stock_reads: list[str] = []

    def _note(self, names: Any) -> None:
        self.stock_reads.extend(n for n in names if n.startswith("APCA_"))

    def __getitem__(self, key: str) -> str:
        self._note([key])
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        self._note([key])
        return super().get(key, default)

    def __contains__(self, key: object) -> bool:
        self._note([key] if isinstance(key, str) else [])
        return super().__contains__(key)

    def __iter__(self) -> Any:
        return super().__iter__()  # names only; defined so dict(self) takes the slow path

    def items(self) -> Any:
        self._note(list(self))
        return super().items()

    def values(self) -> Any:
        self._note(list(self))
        return super().values()

    def copy(self) -> Any:
        self._note(list(self))
        return super().copy()

    def __or__(self, other: Any) -> Any:
        self._note(list(self))
        return super().__or__(other)


@pytest.fixture
def strict(monkeypatch: pytest.MonkeyPatch) -> _StrictEnviron:
    monkeypatch.setenv(STOCK_NAME, STOCK_SECRET)
    monkeypatch.setenv("G100_APCA_API_SECRET_KEY", G100_SECRET)
    recording = _StrictEnviron(dict(os.environ))
    monkeypatch.setattr(os, "environ", recording)
    return recording


def test_r9_the_recorder_sees_a_whole_env_snapshot(strict: _StrictEnviron) -> None:
    dict(os.environ)
    assert STOCK_NAME in strict.stock_reads

    strict.stock_reads.clear()
    os.environ.copy()
    assert STOCK_NAME in strict.stock_reads


def test_r9_no_g100_path_touches_the_stock_secret_through_any_access(
    tmp_path: Path, strict: _StrictEnviron
) -> None:
    text = f"a {G100_SECRET} b"
    assert redacted(text) == "a <redacted> b"
    assert json_safe(text) == "a <redacted> b"
    assert safe_line(text) == "a <redacted> b"
    store = JsonG100ReportStore(tmp_path)
    store.save_intent(report(error=text))
    store.save(report(error=text))
    broker = AlpacaPaperBroker(
        "key-id-value",
        "key-secret-value",
        post=lambda *_a, **_k: _Response(),
        clock=lambda: 0.0,
        sleep=lambda _s: None,
    )
    broker.submit(OrderRequest(order=leg("SPY", None).request.order, client_order_id="hf-1"))

    assert strict.stock_reads == []


class _Response:
    status_code = 200

    def json(self) -> dict[str, str]:
        return {"id": "ord-1"}


def test_apca_scope_the_broker_order_id_check_never_reads_the_stock_secret(
    environ: _RecordingEnviron,
) -> None:
    broker = AlpacaPaperBroker(
        "key-id-value",
        "key-secret-value",
        post=lambda *_a, **_k: _Response(),
        clock=lambda: 0.0,
        sleep=lambda _s: None,
    )
    request = OrderRequest(order=leg("SPY", None).request.order, client_order_id="hf-1")

    result = broker.submit(request)

    assert result.broker_order_id == "ord-1"
    assert STOCK_NAME not in environ.reads
