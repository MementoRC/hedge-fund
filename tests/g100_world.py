"""An offline G100 world: Alpaca's paper API over fake HTTP, synthetic bars and a tmp root.

``AlpacaPaperBroker`` runs for real over ``FakeAlpaca.get`` / ``post`` (clock and sleep
injected), so nothing reaches the network.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from hedge_fund.adapters.account import JsonSnapshotStore
from hedge_fund.adapters.account.file_lock import FileCycleLock
from hedge_fund.adapters.broker.alpaca import (
    ACCOUNT_PATH,
    ORDERS_PATH,
    POSITIONS_PATH,
    AlpacaPaperBroker,
)
from hedge_fund.adapters.g100 import JsonG100ReportStore
from hedge_fund.adapters.ledger import JsonFillStore
from hedge_fund.domain.g100 import G100Report
from hedge_fund.ports.approval import ApprovalGate
from hedge_fund.ports.etf_prices import EtfBars
from hedge_fund.services.g100_cycle import G100Deps, G100Keys, G100Options, run_g100_cycle
from tests.cycle_world import Clock
from tests.etf_bars import FakeEtfBars, synthetic_bars
from tests.fakes import ScriptedApprovalGate

KEY_ID = "g100-key"
SECRET = "g100-secret"  # noqa: S105  # nosec B105 (fake test key)
STOCK_KEY_ID = "stock-key"
KEYS = G100Keys(key_id=KEY_ID, secret_key=SECRET, stock_key_id=STOCK_KEY_ID)

MARCH_31 = date(2025, 3, 31)  # Monday, the last weekday of March
APRIL_30 = date(2025, 4, 30)  # Wednesday, the last weekday of April
MARCH_EVENING = datetime(2025, 3, 31, 23, 30, tzinfo=UTC)  # Mon 19:30 EDT, month-end day
APRIL_MORNING = datetime(2025, 4, 1, 12, 30, tzinfo=UTC)  # Tue 08:30 EDT
APRIL_MIDDAY = datetime(2025, 4, 1, 14, 0, tzinfo=UTC)  # Tue 10:00 EDT, outside the window
APRIL_FILL = datetime(2025, 4, 1, 13, 30, tzinfo=UTC)  # Tue 09:30 EDT, the opening auction
APRIL_EVENING = datetime(2025, 4, 30, 23, 30, tzinfo=UTC)  # Wed 19:30 EDT, month-end day
MAY_EVENING = datetime(2025, 5, 30, 23, 30, tzinfo=UTC)  # Fri 19:30 EDT, month-end day


def world_bars() -> EtfBars:
    return synthetic_bars(date(2024, 12, 2), date(2025, 6, 30))


class HardKill(BaseException):  # noqa: N818  # a SIGKILL stand-in: ``except Exception`` misses it
    """The process dies here: nothing after it runs (see ``WorldReports``)."""


class FakeResponse:
    def __init__(self, status_code: int, payload: Any = None) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        return self._payload


@dataclass
class FakeAlpaca:
    """Alpaca's paper REST API in memory.

    GET /v2/account, /v2/positions and the order lookup; POST /v2/orders stores an
    ``accepted`` order. ``reject_sides`` answers 403 to those sides; ``post_error`` is raised
    by every POST (a crash or Ctrl-C mid-submission). ``lookup_bodies`` overrides a lookup's
    200 body. ``fill`` / ``finish`` move an order on. Every request is in ``calls``.
    """

    equity: float = 100_000.0
    positions: dict[str, int] = field(default_factory=dict)
    orders: dict[str, dict[str, Any]] = field(default_factory=dict)
    lookup_bodies: dict[str, Any] = field(default_factory=dict)
    foreign_orders: list[dict[str, Any]] = field(default_factory=list)  # another root's orders
    reject_sides: set[str] = field(default_factory=set)
    reject_tickers: set[str] = field(default_factory=set)
    reject_message: str = "insufficient buying power"
    post_error: BaseException | None = None
    post_status: int | None = None  # every POST answers this HTTP status (400 -> BrokerError)
    kill_after_posts: int | None = None
    killed: bool = False
    calls: list[str] = field(default_factory=list)
    posted: list[str] = field(default_factory=list)
    looked_up: list[str] = field(default_factory=list)

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append(f"GET {url}")
        if url.endswith(ACCOUNT_PATH):
            return FakeResponse(200, {"equity": str(self.equity)})
        if url.endswith(POSITIONS_PATH):
            return FakeResponse(
                200,
                [_position(ticker, shares) for ticker, shares in sorted(self.positions.items())],
            )
        if url.endswith(ORDERS_PATH):
            return FakeResponse(200, [*self.orders.values(), *self.foreign_orders])
        client_order_id = kwargs["params"]["client_order_id"]
        self.looked_up.append(client_order_id)
        if client_order_id in self.lookup_bodies:
            return FakeResponse(200, self.lookup_bodies[client_order_id])
        if client_order_id in self.orders:
            return FakeResponse(200, self.orders[client_order_id])
        return FakeResponse(404, {"message": "order not found"})

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append(f"POST {url}")
        body = kwargs["json"]
        client_order_id = body["client_order_id"]
        self.posted.append(client_order_id)
        if self.post_error is not None:
            raise self.post_error
        if self.post_status is not None:
            return FakeResponse(self.post_status, {"message": "bad request"})
        if body["side"] in self.reject_sides or body["symbol"] in self.reject_tickers:
            return FakeResponse(403, {"message": self.reject_message})
        self.orders[client_order_id] = {
            "id": f"b-{client_order_id}",
            "client_order_id": client_order_id,
            "status": "accepted",
            "symbol": body["symbol"],
            "side": body["side"],
            "qty": body["qty"],
            "filled_qty": "0",
            "filled_avg_price": None,
            "asset_class": "us_equity",
        }
        if self.kill_after_posts is not None and len(self.posted) >= self.kill_after_posts:
            self.killed = True
            raise HardKill
        return FakeResponse(200, self.orders[client_order_id])

    def fill(self, client_order_id: str, price: float, at: datetime) -> None:
        order = self.orders[client_order_id]
        order.update(
            status="filled",
            filled_qty=order["qty"],
            filled_avg_price=str(price),
            filled_at=at.isoformat(),
        )

    def finish(self, client_order_id: str, status: str) -> None:
        self.orders[client_order_id]["status"] = status

    def broker(self, key_id: str, secret_key: str) -> AlpacaPaperBroker:
        return AlpacaPaperBroker(
            key_id,
            secret_key,
            get=self.get,
            post=self.post,
            clock=lambda: 0.0,
            sleep=lambda _seconds: None,
        )


def _position(ticker: str, shares: int) -> dict[str, Any]:
    return {
        "symbol": ticker,
        "qty": str(abs(shares)),
        "side": "long" if shares > 0 else "short",
        "asset_class": "us_equity",
    }


class BrokenReportStore:
    """G100ReportStore whose writes always fail; ``load_all`` returns nothing."""

    def save(self, report: G100Report) -> None:
        raise OSError("disk full")

    def save_intent(self, report: G100Report) -> None:
        raise OSError("disk full")

    def discard_intent(self, report: G100Report) -> None:
        raise OSError("disk full")

    def load_all(self) -> tuple[G100Report, ...]:
        return ()


class WorldReports:
    """The real JSON store, with two faults: after a ``HardKill`` every ``save`` is another
    ``HardKill`` (the dead process writes nothing), and ``intent_error`` / ``discard_error``
    fail the intent calls."""

    def __init__(self, inner: JsonG100ReportStore, world: G100World) -> None:
        self._inner = inner
        self._world = world

    def save(self, report: G100Report) -> None:
        if self._world.alpaca.killed:
            raise HardKill
        self._inner.save(report)

    def save_intent(self, report: G100Report) -> None:
        if self._world.intent_error is not None:
            raise self._world.intent_error
        self._inner.save_intent(report)

    def discard_intent(self, report: G100Report) -> None:
        if self._world.discard_error is not None:
            raise self._world.discard_error
        self._inner.discard_intent(report)

    def load_all(self) -> tuple[G100Report, ...]:
        return self._inner.load_all()


@dataclass
class G100World:
    """Every fake one G100 run talks to; ``deps()`` wires them over ``root``.

    ``fresh_days`` / ``cached_days`` record the clock day each bars provider was built with;
    ``brokers`` the keys each broker was built with. ``fresh_error`` / ``cached_error`` make
    the fresh (as_of) / cached (tracking) fetch fail.
    """

    root: Path
    now: Clock
    alpaca: FakeAlpaca = field(default_factory=FakeAlpaca)
    data: EtfBars = field(default_factory=world_bars)
    gate: ApprovalGate = field(default_factory=lambda: ScriptedApprovalGate([True]))
    interactive: bool = True
    keys: G100Keys = KEYS
    fresh_error: Exception | None = None
    cached_error: Exception | None = None
    intent_error: Exception | None = None
    discard_error: Exception | None = None
    brokers: list[tuple[str, str]] = field(default_factory=list)
    fresh_days: list[date] = field(default_factory=list)
    cached_days: list[date] = field(default_factory=list)

    def deps(self) -> G100Deps:
        return G100Deps(
            keys=self.keys,
            make_broker=self._broker,
            fresh_bars=self._fresh,
            cached_bars=self._cached,
            now=self.now,
            gate=self.gate,
            is_interactive=lambda: self.interactive,
            lock=FileCycleLock(self.root),
            reports=WorldReports(JsonG100ReportStore(self.root), self),
            fills=JsonFillStore(self.root),
            snapshots=JsonSnapshotStore(self.root),
        )

    def run(self, at: datetime | None = None, **options: Any) -> G100Report:
        """One run at ``at`` (else the current clock) with ``G100Options(**options)``."""
        if at is not None:
            self.now = Clock(at)
        return run_g100_cycle(self.deps(), G100Options(**options))

    def answer(self, *answers: bool) -> None:
        self.gate = ScriptedApprovalGate(list(answers))

    def reports(self) -> tuple[G100Report, ...]:
        return JsonG100ReportStore(self.root).load_all()

    def fill_all(self, report: G100Report, price: float | None = None) -> None:
        """Fill every accepted leg of ``report`` at ``price`` (else its ref price) at the open."""
        for leg in report.orders:
            cid = leg.request.client_order_id
            if cid in self.alpaca.orders:
                self.alpaca.fill(
                    cid, leg.request.order.ref_price if price is None else price, APRIL_FILL
                )

    def _broker(self, key_id: str, secret_key: str) -> AlpacaPaperBroker:
        self.brokers.append((key_id, secret_key))
        return self.alpaca.broker(key_id, secret_key)

    def _fresh(self, today: date) -> FakeEtfBars:
        self.fresh_days.append(today)
        if self.fresh_error is not None:
            raise self.fresh_error
        return FakeEtfBars(self.data)

    def _cached(self, today: date) -> FakeEtfBars:
        self.cached_days.append(today)
        if self.cached_error is not None:
            raise self.cached_error
        return FakeEtfBars(self.data)
