"""Cycle reports as JSON files, one per run: an audit trail, not the Layer 7 ledger."""

from __future__ import annotations

import json
from datetime import UTC
from pathlib import Path

from hedge_fund.adapters._json import jsonable
from hedge_fund.adapters.cycle.decode import decode_report
from hedge_fund.adapters.data._atomic import atomic_create
from hedge_fund.domain.cycle import CycleReport
from hedge_fund.domain.ledger import ReportLoad

RUNS_DIR = "runs"
INTENT_SUFFIX = ".intent.json"


class JsonCycleReportStore:
    """CycleReportStore writing ``<root>/runs/<as_of>_<HHMMSS>.json``.

    ``HHMMSS`` is ``started_at`` converted to UTC. The body is one object keyed by the
    ``CycleReport`` fields in field order (see ``adapters._json.jsonable``), written with
    ``indent=2``.
    """

    def __init__(self, root: Path) -> None:
        self._dir = Path(root) / RUNS_DIR

    def save(self, report: CycleReport) -> None:
        """Write atomically; FileExistsError, writing nothing, if the name is taken."""
        self._write(self._path(report, ".json"), report, "a report for a run")

    def save_intent(self, report: CycleReport) -> None:
        """Write ``<stem>.intent.json`` atomically (same checks as ``save``).

        FileExistsError, writing nothing, if the final report name is taken too: that run's
        own report could never be saved and ``load_all`` would drop this intent.
        """
        final = self._path(report, ".json")
        if final.exists():
            raise FileExistsError(f"{final}: a report for a run started in this second exists")
        self._write(self._path(report, INTENT_SUFFIX), report, "an intent for a run")

    def discard_intent(self, report: CycleReport) -> None:
        """Remove the intent; a missing file is fine."""
        self._path(report, INTENT_SUFFIX).unlink(missing_ok=True)

    def _path(self, report: CycleReport, suffix: str) -> Path:
        stamp = report.started_at.astimezone(UTC).strftime("%H%M%S")
        return self._dir / f"{report.as_of.isoformat()}_{stamp}{suffix}"

    def _write(self, path: Path, report: CycleReport, what: str) -> None:
        body = json.dumps(jsonable(report), indent=2, allow_nan=False)
        try:
            atomic_create(path, lambda tmp: tmp.write_text(body, encoding="utf-8"))
        except FileExistsError as exc:
            raise FileExistsError(f"{path}: {what} started in this second exists") from exc

    def load_all(self) -> ReportLoad:
        """Decode every ``runs/*.json`` (temp files end in ``.tmp`` and never match).

        A file that cannot be read or decoded is listed in ``unreadable`` under its name;
        reports are sorted by ``started_at``. A missing ``runs`` directory loads nothing.
        """
        reports: list[CycleReport] = []
        unreadable: dict[str, str] = {}
        intents: dict[str, CycleReport] = {}
        finals: dict[str, CycleReport] = {}
        for path in sorted(self._dir.glob("*.json")):
            try:
                report = decode_report(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
                unreadable[path.name] = f"{type(exc).__name__}: {exc}"
                continue
            if path.name.endswith(INTENT_SUFFIX):
                intents[path.name.removesuffix(INTENT_SUFFIX)] = report
            else:
                finals[path.name.removesuffix(".json")] = report
        reports.extend(finals.values())
        for stem, intent in intents.items():
            # redundant only when its own final report decodes: an unreadable file, or a
            # dry run that took the same name, does not replace the live run's intent
            final = finals.get(stem)
            if final is None or final.dry_run != intent.dry_run:
                reports.append(intent)
        reports.sort(key=lambda report: report.started_at)
        return ReportLoad(reports=tuple(reports), unreadable=unreadable)
