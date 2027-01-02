"""G100 reports as write-once JSON files, one per run: ``<root>/runs/<as_of>_<start>.json``.

``<start>`` is ``started_at`` in UTC as ``YYYYMMDDTHHMMSSZ``; a run refused before its as_of
was resolved is filed under ``unresolved``. The body is ``jsonable(report)``; the decoder is
its inverse. An unreadable report fails the load (fail closed: it may hold a sent order).

``<as_of>_<start>.intent.json`` is the INTERRUPTED report written before any order is sent;
it is dropped on load once ``<as_of>_<start>.json`` exists.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Iterator, Mapping
from datetime import UTC, date
from pathlib import Path
from typing import Any

from hedge_fund.adapters._json import (
    decode_bool,
    decode_float,
    decode_instant,
    decode_int,
    decode_optional,
    jsonable,
)
from hedge_fund.adapters.data._atomic import atomic_create
from hedge_fund.domain.execution import OrderRequest, SubmitStatus
from hedge_fund.domain.g100 import (
    Approval,
    G100Leg,
    G100Report,
    G100Status,
    G100Tracking,
    TrackingExcluded,
)
from hedge_fund.domain.orders import Holding, Order, OrderAction, OrderPlan
from hedge_fund.domain.risk import Violation
from hedge_fund.redaction import (
    builds_credential,
    describe_cause,
    exception_chain,
    json_safe,
    safe_lines,
    spells_credential,
    written_form,
)

G100_RUNS_DIR = "runs"
UNRESOLVED = "unresolved"
INTENT_SUFFIX = ".intent.json"
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


class JsonG100ReportStore:
    """G100ReportStore over ``<root>/runs``; writes go through ``atomic_create``."""

    def __init__(self, root: Path) -> None:
        self._dir = Path(root) / G100_RUNS_DIR

    def save(self, report: G100Report) -> None:
        """Write atomically; FileExistsError, writing nothing, if the name is taken."""
        self._write(self._path(report, ".json"), report, "a G100 report for a run")

    def save_intent(self, report: G100Report) -> None:
        """Write ``<stem>.intent.json`` atomically (same checks as ``save``).

        FileExistsError, writing nothing, if the final report name is taken too: that run's own
        report could never be saved and ``load_all`` would drop this intent.
        """
        final = self._path(report, ".json")
        if final.exists():
            raise FileExistsError(f"{final}: a G100 report for a run started in this second exists")
        self._write(self._path(report, INTENT_SUFFIX), report, "a G100 intent for a run")

    def discard_intent(self, report: G100Report) -> None:
        """Remove the intent; a missing file is fine."""
        self._path(report, INTENT_SUFFIX).unlink(missing_ok=True)

    def _path(self, report: G100Report, suffix: str) -> Path:
        stamp = report.started_at.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
        day = UNRESOLVED if report.as_of is None else report.as_of.isoformat()
        return self._dir / f"{day}_{stamp}{suffix}"

    def _write(self, path: Path, report: G100Report, what: str) -> None:
        try:
            # Only the diagnostic text can hold a credential: every other field is written as is.
            masked = tuple(
                dataclasses.replace(leg, reason=_diagnostic(leg.reason)) for leg in report.orders
            )
            tracking = report.tracking
            if isinstance(tracking, TrackingExcluded):
                tracking = dataclasses.replace(tracking, reason=json_safe(_str(tracking.reason)))
            encoded = jsonable(
                dataclasses.replace(
                    report, orders=masked, error=_diagnostic(report.error), tracking=tracking
                )
            )
            body = json.dumps(encoded, indent=2, allow_nan=False, ensure_ascii=False)
            # a lone surrogate (an operational field) would not encode as UTF-8: JSON-escape it
            body = _escape_surrogates(body)
            # an operational value is never rewritten: one that holds a credential as it is stays
            # (an id may legitimately contain a short configured value), but the escaping must not
            # build one, and a broker-supplied symbol or a veto text must not hold one at all
            if any(_escape_builds_credential(text) for text in _string_values(encoded)):
                raise ValueError("the JSON escapes would spell a configured credential")
            if any(spells_credential(text) for text in _broker_text(report)):
                raise ValueError("a symbol or veto text holds a configured credential")
            loaded = json.loads(body)
            if _escape_surrogates(json.dumps(loaded, indent=2, ensure_ascii=False)) != body:
                raise ValueError("the text would not read back exactly")
            decode_g100_report(loaded)
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
            problem = f"{path.name}: G100 report would not decode: {describe_cause(exc)}"
            raise ValueError(safe_lines(problem)) from _safe_cause(exc)
        try:
            atomic_create(path, lambda tmp: tmp.write_text(body, encoding="utf-8"))
        except FileExistsError as exc:
            raise FileExistsError(f"{path}: {what} started in this second exists") from exc

    def load_all(self) -> tuple[G100Report, ...]:
        """Every ``runs/*.json`` by ``started_at``; ValueError naming a file that does not decode.

        An intent whose final report exists (a failed discard left it) is dropped unread.
        """
        reports: list[G100Report] = []
        for path in sorted(self._dir.glob("*.json")):
            if (
                path.name.endswith(INTENT_SUFFIX)
                and path.with_name(path.name.removesuffix(INTENT_SUFFIX) + ".json").exists()
            ):
                continue
            try:
                reports.append(decode_g100_report(json.loads(path.read_text(encoding="utf-8"))))
            except (KeyError, TypeError, ValueError, AttributeError, OverflowError, OSError) as exc:
                problem = f"{path.name}: unreadable G100 report: {describe_cause(exc)}"
                raise ValueError(safe_lines(problem)) from _safe_cause(exc)
        return tuple(sorted(reports, key=lambda report: report.started_at))


def holds_stock_reports(root: Path) -> bool:
    """True when ``<root>/runs`` holds a stock cycle report (a JSON object with ``outcome``)."""
    for path in sorted((Path(root) / G100_RUNS_DIR).glob("*.json")):
        try:
            body = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(body, dict) and "outcome" in body:
            return True
    return False


def decode_g100_report(obj: Mapping[str, Any]) -> G100Report:
    """The G100Report whose ``jsonable`` form is ``obj``; KeyError / TypeError / ValueError."""
    return G100Report(
        status=G100Status(obj["status"]),
        as_of=decode_optional(obj["as_of"], date.fromisoformat),
        started_at=decode_instant(obj["started_at"]),
        finished_at=decode_instant(obj["finished_at"]),
        dry_run=decode_bool(obj["dry_run"]),
        late=decode_bool(obj["late"]),
        tracking_excluded=decode_bool(obj["tracking_excluded"]),
        delay_weekdays=decode_optional(obj["delay_weekdays"], decode_int),
        pre_trade_equity=decode_optional(obj["pre_trade_equity"], decode_float),
        equity_observed_at=decode_optional(obj["equity_observed_at"], decode_instant),
        holdings=tuple(
            Holding(ticker=_str(item["ticker"]), shares=decode_int(item["shares"]))
            for item in obj["holdings"]
        ),
        reference_prices=_floats(obj["reference_prices"]),
        planned_orders=decode_optional(obj["planned_orders"], _plan),
        orders=tuple(_leg(item) for item in obj["orders"]),
        planned_client_order_ids=_strings(obj["planned_client_order_ids"]),
        execution_interrupted=decode_bool(obj["execution_interrupted"]),
        violations=tuple(_violation(item) for item in obj["violations"]),
        approval=Approval(obj["approval"]),
        tracking=decode_optional(obj["tracking"], _tracking),
        failed_stage=_optional_str(obj["failed_stage"]),
        error=_optional_str(obj["error"]),
    )


def _escape_surrogates(text: str) -> str:
    return _LONE_SURROGATE.sub(lambda m: f"\\u{ord(m.group()):04x}", text)


_SCHEMA_KEYS = frozenset(
    field.name
    for cls in (
        G100Report,
        G100Leg,
        OrderRequest,
        Order,
        OrderPlan,
        G100Tracking,
        TrackingExcluded,
        Violation,
    )
    for field in dataclasses.fields(cls)
)


def _string_values(node: Any) -> Iterator[str]:
    """Every string VALUE and every dynamic key (a ticker, an order id) under ``node``.

    A fixed schema field name is never checked.
    """
    if isinstance(node, str):
        yield node
    elif isinstance(node, Mapping):
        for key, item in node.items():
            if key not in _SCHEMA_KEYS:
                yield from _string_values(key)
            yield from _string_values(item)
    elif isinstance(node, list | tuple):
        for item in node:
            yield from _string_values(item)


def _escape_builds_credential(value: str) -> bool:
    """Whether the written form of ``value`` holds a credential that ``value`` itself does not."""
    return builds_credential(value, written_form(value))


def _broker_text(report: G100Report) -> Iterator[str]:
    """The texts that come from the broker and are printed: symbols and veto checks / details."""
    for holding in report.holdings:
        yield _str(holding.ticker)
    for violation in report.violations:
        yield _str(violation.check)
        yield _str(violation.detail)


def _safe_cause(exc: BaseException) -> BaseException | None:
    """``exc`` unless it, or anything it chains to, quotes a configured credential."""
    for link in exception_chain(exc):
        if spells_credential(describe_cause(link)):
            return None
    return exc


def _diagnostic(value: Any) -> str | None:
    """A reason or error made safe to write; anything but None or a str is refused (TypeError)."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"expected a string or None, got {type(value).__name__}")
    return json_safe(value)


def _str(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"expected a string, got {type(value).__name__}")
    return value


def _optional_str(value: Any) -> str | None:
    return decode_optional(value, _str)


def _strings(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise TypeError(f"expected a list of strings, got {value!r}")
    return tuple(value)


def _str_map(value: Any) -> dict[str, str]:
    if not isinstance(value, dict) or not all(
        isinstance(key, str) and isinstance(item, str) for key, item in value.items()
    ):
        raise TypeError(f"expected a string-to-string object, got {value!r}")
    return dict(value)


def _floats(obj: Mapping[str, Any]) -> dict[str, float]:
    return {str(key): decode_float(value) for key, value in obj.items()}


def _order(obj: Mapping[str, Any]) -> Order:
    return Order(
        ticker=_str(obj["ticker"]),
        action=OrderAction(obj["action"]),
        shares=decode_int(obj["shares"]),
        ref_price=decode_float(obj["ref_price"]),
        notional=decode_float(obj["notional"]),
    )


def _plan(obj: Mapping[str, Any]) -> OrderPlan:
    return OrderPlan(
        as_of=date.fromisoformat(obj["as_of"]),
        orders=tuple(_order(item) for item in obj["orders"]),
        skipped=_str_map(obj["skipped"]),
        residual_weight=_floats(obj["residual_weight"]),
        blocked=_optional_str(obj["blocked"]),
    )


def _leg(obj: Mapping[str, Any]) -> G100Leg:
    request = obj["request"]
    return G100Leg(
        request=OrderRequest(
            order=_order(request["order"]), client_order_id=_str(request["client_order_id"])
        ),
        status=decode_optional(obj["status"], SubmitStatus),
        broker_order_id=_optional_str(obj["broker_order_id"]),
        reason=_optional_str(obj["reason"]),
    )


def _violation(obj: Mapping[str, Any]) -> Violation:
    return Violation(
        check=_str(obj["check"]),
        observed=decode_float(obj["observed"]),
        limit=decode_float(obj["limit"]),
        detail=_str(obj["detail"]),
    )


def _tracking(obj: Mapping[str, Any]) -> G100Tracking | TrackingExcluded:
    if "reason" in obj:
        return TrackingExcluded(
            reason=_str(obj["reason"]),
            inception_as_of=decode_optional(obj["inception_as_of"], date.fromisoformat),
            inception_equity=decode_optional(obj["inception_equity"], decode_float),
        )
    return G100Tracking(
        inception_as_of=date.fromisoformat(obj["inception_as_of"]),
        inception_equity=decode_float(obj["inception_equity"]),
        sim_nav=decode_float(obj["sim_nav"]),
        paper_nav=decode_float(obj["paper_nav"]),
        tracking_diff=decode_float(obj["tracking_diff"]),
        tracking_error=decode_optional(obj["tracking_error"], decode_float),
        weight_drift=_floats(obj["weight_drift"]),
        residual_cash_weight=decode_float(obj["residual_cash_weight"]),
        slippage=_floats(obj["slippage"]),
        mean_slippage=decode_optional(obj["mean_slippage"], decode_float),
    )
