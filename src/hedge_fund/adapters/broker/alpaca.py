"""Broker backed by Alpaca's paper-trading REST API.

The host is the paper endpoint, fixed in BASE_URL with no constructor or env override, so
no live-money path exists. Requests are spaced MIN_REQUEST_INTERVAL apart; HTTP 429, 5xx,
timeouts and connection errors are retried MAX_RETRIES times with exponential backoff.
Retrying a POST is safe: a repeat of an order that did reach Alpaca comes back as a
duplicate client_order_id.
"""

from __future__ import annotations

import functools
import math
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any, cast

import requests

from hedge_fund.domain.execution import Account, OrderRequest, SubmitResult, SubmitStatus
from hedge_fund.domain.ledger import OrderState, OrderStatus
from hedge_fund.domain.orders import Holding, OrderAction
from hedge_fund.engine.ledger import canonical_symbol
from hedge_fund.ports.broker import BrokerError, OrderDataError
from hedge_fund.redaction import (
    describe_cause,
    exception_chain,
    holds_secret,
    mask_secrets,
    safe_str,
)

BASE_URL = "https://paper-api.alpaca.markets"
KEY_ID_ENV = "APCA_API_KEY_ID"
SECRET_KEY_ENV = "APCA_API_SECRET_KEY"  # noqa: S105  # nosec B105 (env var name, not a secret)
MIN_REQUEST_INTERVAL = 0.3  # seconds; stays under Alpaca's 200 requests per minute
MAX_RETRIES = 3
BACKOFF_SECONDS = 1.0  # 1 s, 2 s, 4 s
REQUEST_TIMEOUT = 30
MAX_LISTED = 500  # Alpaca's page size for the order list

ACCOUNT_PATH = "/v2/account"
POSITIONS_PATH = "/v2/positions"
ORDERS_PATH = "/v2/orders"
LOOKUP_PATH = "/v2/orders:by_client_order_id"

_SIDE_SIGN = {"long": 1, "short": -1}
_ORDER_SIDE = {
    OrderAction.BUY: "buy",
    OrderAction.BUY_TO_COVER: "buy",
    OrderAction.SELL: "sell",
    OrderAction.SELL_SHORT: "sell",
}
_DEAD_STATUSES = frozenset({"canceled", "expired", "rejected"})
_ZERO_FILL_STATES = {
    "canceled": OrderState.CANCELED,
    "expired": OrderState.EXPIRED,
    "rejected": OrderState.REJECTED,
}
_PENDING_STATUSES = frozenset(
    {
        "new",
        "accepted",
        "pending_new",
        "accepted_for_bidding",
        "partially_filled",
        "done_for_day",
        "pending_cancel",
        "pending_replace",
        "calculated",
        "stopped",
        "suspended",
    }
)

HttpCall = Callable[..., Any]


def _sealed[Method: Callable[..., Any]](method: Method) -> Method:
    """Make a public method raise only errors with this broker's keys masked: whatever the
    broker sent and a parser quoted (a field, a symbol, a chained ValueError) is scrubbed here."""

    @functools.wraps(method)
    def wrapper(self: AlpacaPaperBroker, *args: Any, **kwargs: Any) -> Any:
        try:
            return method(self, *args, **kwargs)
        except BrokerError as exc:
            sealed = self._sealed_error(exc)
        raise sealed  # outside the handler, so no __context__ keeps the original

    return cast(Method, wrapper)


class AlpacaPaperBroker:
    """Alpaca paper account: equity, signed holdings and market-on-open order submission.

    Keys come from the arguments or APCA_API_KEY_ID / APCA_API_SECRET_KEY and are sent as
    the APCA-API-KEY-ID / APCA-API-SECRET-KEY headers. Every failure raises BrokerError.
    Redirects are never followed (the keys and the order body would go to the new host), so
    a 3xx answer is an unexpected status and raises BrokerError.
    """

    def __init__(
        self,
        key_id: str | None = None,
        secret_key: str | None = None,
        *,
        get: HttpCall | None = None,
        post: HttpCall | None = None,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        key_id = key_id if key_id is not None else os.environ.get(KEY_ID_ENV)
        secret_key = secret_key if secret_key is not None else os.environ.get(SECRET_KEY_ENV)
        if not key_id:
            raise BrokerError(f"{KEY_ID_ENV} is not set")
        if not secret_key:
            raise BrokerError(f"{SECRET_KEY_ENV} is not set")
        self._headers = {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret_key}
        self._get: HttpCall = get if get is not None else requests.get
        self._post: HttpCall = post if post is not None else requests.post
        self._clock = clock if clock is not None else time.monotonic
        self._sleep = sleep if sleep is not None else time.sleep
        self._last_request: float | None = None

    @_sealed
    def account(self) -> Account:
        """Account equity; the body must hold a string ``equity`` parsing to a finite float."""
        what = f"GET {ACCOUNT_PATH}"
        body = self._get_json(ACCOUNT_PATH)
        equity = body.get("equity") if isinstance(body, dict) else None
        if not isinstance(equity, str):
            raise BrokerError(f"{what}: equity is missing or not a string")
        try:
            value = float(equity)
        except ValueError as exc:
            raise BrokerError(f"{what}: equity {equity!r} is not a number") from exc
        if not math.isfinite(value):
            raise BrokerError(f"{what}: equity {equity!r} is not finite")
        account_id = body.get("id")
        if not isinstance(account_id, str) or not account_id:
            return Account(equity=value, account_id=None)
        return Account(
            equity=value, account_id=self._clean_id(account_id, what, field="account id")
        )

    @_sealed
    def open_order_count(self) -> int:
        """How many orders are open (Alpaca's ``status=open``, up to 500); BrokerError when
        the body is not an array."""
        response = self._get_response(
            ORDERS_PATH, {"status": "open", "limit": "500", "nested": "false"}
        )
        if response.status_code != 200:
            raise BrokerError(f"GET {ORDERS_PATH}: HTTP {response.status_code}")
        body = _json(response, f"GET {ORDERS_PATH}")
        if not isinstance(body, list):
            raise BrokerError(f"GET {ORDERS_PATH}: body is not an array")
        return len(body)

    @_sealed
    def positions(self) -> tuple[Holding, ...]:
        """Signed whole-share holdings sorted by ticker, one per ticker, none with zero shares.

        The sign comes from ``side`` (Alpaca does not say whether a short ``qty`` is
        negative). Raises BrokerError on a malformed entry, a non-equity asset, a ``qty`` that
        is not a whole number, or a duplicate symbol.
        """
        body = self._get_json(POSITIONS_PATH)
        if not isinstance(body, list):
            raise BrokerError(f"GET {POSITIONS_PATH}: body is not an array")
        shares: dict[str, int] = {}
        for entry in body:
            ticker, signed = _position(entry)
            if self._holds_key(ticker) or self._holds_key(canonical_symbol(ticker)):
                raise BrokerError(f"GET {POSITIONS_PATH}: a position symbol holds a credential")
            if ticker in shares:
                raise BrokerError(f"GET {POSITIONS_PATH}: duplicate symbol {ticker!r}")
            shares[ticker] = signed
        return tuple(
            Holding(ticker=ticker, shares=signed)
            for ticker, signed in sorted(shares.items())
            if signed != 0
        )

    @_sealed
    def submit(self, request: OrderRequest) -> SubmitResult:
        """Market order for the opening auction (``time_in_force=opg``).

        200 -> ACCEPTED; 403 -> REJECTED; 422 -> look the id up: DUPLICATE when an order
        with it is live or filled, else REJECTED. Any other status raises BrokerError.
        """
        order = request.order
        body = {
            "symbol": order.ticker.replace("-", "."),
            "qty": str(order.shares),
            "side": _ORDER_SIDE[order.action],
            "type": "market",
            "time_in_force": "opg",
            "client_order_id": request.client_order_id,
        }
        what = f"POST {ORDERS_PATH}"
        response = self._call(
            what,
            lambda: self._post(
                BASE_URL + ORDERS_PATH,
                headers=self._headers,
                json=body,
                timeout=REQUEST_TIMEOUT,
                allow_redirects=False,
            ),
        )
        status = response.status_code
        if status == 200:
            order_id = self._clean_id(_order_id(_json(response, what), what), what)
            return _result(request, SubmitStatus.ACCEPTED, broker_order_id=order_id)
        if status == 403:
            return _result(request, SubmitStatus.REJECTED, reason=self._scrub(_reason(response)))
        if status == 422:
            return self._resolve_422(request, self._scrub(_reason(response)))
        raise BrokerError(f"{what}: HTTP {status}")

    @_sealed
    def order_ids_since(self, since: datetime) -> tuple[str, ...]:
        """The client_order_id of every order (any status) submitted after ``since``, newest
        first. BrokerError on a body that is not an array of objects with string ids, or a page
        of MAX_LISTED orders (the list may be cut short, so it cannot be trusted)."""
        what = f"GET {ORDERS_PATH}"
        response = self._get_response(
            ORDERS_PATH,
            {
                "status": "all",
                "after": since.isoformat(),
                "limit": str(MAX_LISTED),
                "direction": "desc",
                "nested": "false",
            },
        )
        if response.status_code != 200:
            raise BrokerError(f"{what}: HTTP {response.status_code}")
        body = _json(response, what)
        if not isinstance(body, list):
            raise BrokerError(f"{what}: body is not an array")
        if len(body) >= MAX_LISTED:
            raise BrokerError(f"{what}: {MAX_LISTED} orders or more, the list may be cut short")
        ids = [entry.get("client_order_id") if isinstance(entry, dict) else None for entry in body]
        if not all(isinstance(client_order_id, str) for client_order_id in ids):
            raise BrokerError(f"{what}: an order has no client_order_id")
        return tuple(cast(list[str], ids))

    @_sealed
    def order_status(self, client_order_id: str) -> OrderStatus:
        """The order with ``client_order_id``, read-only.

        404 -> NOT_FOUND. On 200: ``filled`` -> FILLED; ``canceled`` / ``expired`` /
        ``rejected`` -> PARTIAL_TERMINAL when shares filled, else CANCELED / EXPIRED /
        REJECTED; the statuses in _PENDING_STATUSES -> PENDING; any other status (``replaced``,
        ``held``, ...) -> UNRECOGNISED with the raw status in ``broker_state``. An unusable
        200 body raises OrderDataError; any other HTTP status or a transport failure raises
        BrokerError.
        """
        response = self._get_response(LOOKUP_PATH, {"client_order_id": client_order_id})
        status = response.status_code
        if status == 404:
            return OrderStatus(
                client_order_id=client_order_id,
                state=OrderState.NOT_FOUND,
                broker_order_id=None,
                ticker=None,
                side=None,
                filled_shares=Decimal(0),
                avg_price=None,
                filled_at=None,
                broker_state=None,
            )
        if status != 200:
            raise BrokerError(f"GET {LOOKUP_PATH}: HTTP {status}")
        try:
            body = response.json()
        except ValueError as exc:
            raise OrderDataError(f"GET {LOOKUP_PATH}: invalid JSON: {safe_str(exc)}") from exc
        found = _order_status(body, client_order_id)
        what = f"GET {LOOKUP_PATH}"
        for label, text in (
            ("order id", found.broker_order_id),
            ("symbol", found.ticker),
            ("side", found.side),
            ("status", found.broker_state),
        ):
            self._clean_id(text or "", what, OrderDataError, field=label)
        return found

    def _resolve_422(self, request: OrderRequest, reason: str) -> SubmitResult:
        """Alpaca does not document its duplicate-id response, so look the id up.

        Found and live or filled -> DUPLICATE. Found but canceled, expired or rejected with
        nothing filled -> REJECTED (the id is used up and nothing is live; 6d reconciles); with
        shares filled -> DUPLICATE, so settle reconciles the fill. 404 -> REJECTED with
        the 422's ``reason``. Any other status or a malformed order raises BrokerError.
        """
        what = f"GET {LOOKUP_PATH}"
        client_order_id = request.client_order_id
        response = self._get_response(LOOKUP_PATH, {"client_order_id": client_order_id})
        status = response.status_code
        if status == 404:
            return _result(request, SubmitStatus.REJECTED, reason=reason)
        if status != 200:
            raise BrokerError(f"{what}: HTTP {status}")
        order_id, order_status, filled = _existing_order(
            _json(response, what), client_order_id, what
        )
        if order_status in _DEAD_STATUSES and filled is not None and filled == 0:
            return _result(
                request, SubmitStatus.REJECTED, reason=self._scrub(f"existing order {order_status}")
            )
        order_id = self._clean_id(order_id, what)
        return _result(request, SubmitStatus.DUPLICATE, broker_order_id=order_id)

    def _clean_id(
        self,
        order_id: str,
        what: str,
        error: type[BrokerError] = BrokerError,
        *,
        field: str = "order id",
    ) -> str:
        """``order_id``, refused (never rewritten, never quoted) if it echoes a credential.

        The credentials are this broker's own keys, the ones it sends, raw or escaped: a G100
        broker is built with the G100 keys, a stock broker with the stock ones. No env var is
        read here. ``error`` is what is raised; ``field`` names what was refused.
        """
        if self._holds_key(order_id):
            raise error(f"{what}: the {field} echoes a credential")
        return order_id

    def _holds_key(self, text: str) -> bool:
        """Whether ``text`` holds a key this broker sends (one of 4+ chars), raw, escaped, or as
        the report writes it."""
        return holds_secret(text, self._headers.values())

    def _scrub(self, message: str) -> str:
        """``message`` with this broker's own keys masked (no env is read)."""
        return mask_secrets(message, self._headers.values())

    def _sendable(self) -> bool:
        """Whether every header value encodes as Latin-1, which HTTP headers require."""
        try:
            for value in self._headers.values():
                value.encode("latin-1")
        except UnicodeEncodeError:
            return False
        return True

    def _safe_cause(self, cause: BaseException | None) -> BaseException | None:
        """``cause`` unless it, its notes, or anything it chains to quotes a key or is a Requests
        error (which carries the request, so the headers), along both ``__cause__`` and
        ``__context__`` links."""
        for link in exception_chain(cause):
            if isinstance(link, requests.RequestException) or self._holds_key(describe_cause(link)):
                return None
        return cause

    def _sealed_error(self, exc: BrokerError) -> BrokerError:
        """A fresh error of the same kind: message masked, cause kept only if it is safe.

        Only the two known classes are rebuilt: a subclass's own constructor is never called."""
        kind = OrderDataError if isinstance(exc, OrderDataError) else BrokerError
        sealed = kind(self._scrub(safe_str(exc)))
        sealed.__cause__ = self._safe_cause(exc.__cause__)
        return sealed

    def _get_json(self, path: str) -> Any:
        """Parsed body of a GET that must answer 200."""
        response = self._get_response(path)
        if response.status_code != 200:
            raise BrokerError(f"GET {path}: HTTP {response.status_code}")
        return _json(response, f"GET {path}")

    def _get_response(self, path: str, params: dict[str, str] | None = None) -> Any:
        return self._call(
            f"GET {path}",
            lambda: self._get(
                BASE_URL + path,
                headers=self._headers,
                params=params,
                timeout=REQUEST_TIMEOUT,
                allow_redirects=False,
            ),
        )

    def _call(self, what: str, send: Callable[[], Any]) -> Any:
        """Response of ``send()`` after throttling, with retries and backoff.

        429, 5xx, timeouts and connection errors are retried MAX_RETRIES times, then raise
        BrokerError (chained to the last transport error, if any). Other request errors
        raise at once. Every other status is returned for the caller to map.
        """
        if not self._sendable():  # requests would raise UnicodeEncodeError holding the value
            raise BrokerError(f"{what}: a credential cannot be sent in an HTTP header")
        failure = ""
        cause: Exception | None = None
        for attempt in range(MAX_RETRIES + 1):
            if attempt:
                self._sleep(BACKOFF_SECONDS * 2 ** (attempt - 1))
            self._throttle()
            fatal: requests.RequestException | None = None
            try:
                response = send()
            except (requests.Timeout, requests.ConnectionError) as exc:
                failure, cause = describe_cause(exc), exc
                continue
            except requests.RequestException as exc:
                fatal = exc
            if fatal is not None:  # raised outside the handler: no __context__ keeps the error
                raise BrokerError(self._scrub(f"{what}: {safe_str(fatal)}")) from self._safe_cause(
                    fatal
                )
            status = response.status_code
            if status == 429 or status >= 500:
                failure, cause = f"HTTP {status}", None
                continue
            return response
        raise BrokerError(
            self._scrub(f"{what}: {failure}; gave up after {MAX_RETRIES} retries")
        ) from self._safe_cause(cause)

    def _throttle(self) -> None:
        if self._last_request is not None:
            wait = self._last_request + MIN_REQUEST_INTERVAL - self._clock()
            if wait > 0:
                self._sleep(wait)
        self._last_request = self._clock()


def _json(response: Any, what: str) -> Any:
    try:
        return response.json()
    except ValueError as exc:
        raise BrokerError(f"{what}: invalid JSON: {safe_str(exc)}") from exc


def _position(entry: Any) -> tuple[str, int]:
    """(ticker, signed shares) of one /v2/positions entry."""
    what = f"GET {POSITIONS_PATH}"
    if not isinstance(entry, dict):
        raise BrokerError(f"{what}: position is not an object")
    symbol, qty, side = entry.get("symbol"), entry.get("qty"), entry.get("side")
    if not isinstance(symbol, str) or not symbol:
        raise BrokerError(f"{what}: position symbol is missing or not a string")
    if not isinstance(qty, str) or not isinstance(side, str) or side not in _SIDE_SIGN:
        raise BrokerError(f"{what}: {symbol} has a malformed qty or side")
    asset_class = entry.get("asset_class")
    if asset_class != "us_equity":
        raise BrokerError(f"{what}: {symbol} asset_class {asset_class!r} is not us_equity")
    return symbol, _SIDE_SIGN[side] * abs(_whole_shares(qty, symbol))


def _whole_shares(qty: str, symbol: str) -> int:
    """``qty`` as an int: finite, integral and written without an exponent."""
    what = f"GET {POSITIONS_PATH}"
    try:
        value = Decimal(qty)
    except InvalidOperation as exc:
        raise BrokerError(f"{what}: {symbol} qty {qty!r} is not a number") from exc
    if not value.is_finite() or "e" in qty.lower() or value != value.to_integral_value():
        raise BrokerError(f"{what}: {symbol} qty {qty!r} is not a whole number")
    return int(value)


def _result(
    request: OrderRequest,
    status: SubmitStatus,
    *,
    broker_order_id: str | None = None,
    reason: str | None = None,
) -> SubmitResult:
    return SubmitResult(
        request=request, status=status, broker_order_id=broker_order_id, reason=reason
    )


def _order_id(body: Any, what: str) -> str:
    """Non-empty string ``id`` of an order object."""
    order_id = body.get("id") if isinstance(body, dict) else None
    if not isinstance(order_id, str) or not order_id:
        raise BrokerError(f"{what}: response has no order id")
    return order_id


def _existing_order(body: Any, client_order_id: str, what: str) -> tuple[str, str, Decimal | None]:
    """(id, status, filled_qty) of the looked-up order, which must carry ``client_order_id``.

    ``filled_qty`` is None when absent (never assumed to be 0); a present one must be a finite,
    non-negative count.
    """
    if not isinstance(body, dict) or body.get("client_order_id") != client_order_id:
        raise BrokerError(f"{what}: response is not the order {client_order_id!r}")
    order_id, status = body.get("id"), body.get("status")
    if not isinstance(order_id, str) or not order_id or not isinstance(status, str):
        raise BrokerError(f"{what}: order {client_order_id!r} lacks an id or a status")
    filled = _filled_qty(body["filled_qty"], what) if "filled_qty" in body else None
    return order_id, status, filled


def _order_status(body: Any, client_order_id: str) -> OrderStatus:
    """The OrderStatus of a 200 lookup body; OrderDataError when it is unusable.

    ``filled_at`` is set for FILLED (``filled_at``) and PARTIAL_TERMINAL (``filled_at``, else
    ``updated_at``, which Alpaca may set alone on a canceled or expired partial), else None.
    """
    if not isinstance(body, dict) or body.get("client_order_id") != client_order_id:
        raise OrderDataError(f"GET {LOOKUP_PATH}: response is not the order {client_order_id!r}")
    what = f"GET {LOOKUP_PATH}: order {client_order_id!r}"
    asset_class = body.get("asset_class")
    if asset_class != "us_equity":
        raise OrderDataError(f"{what}: asset_class {asset_class!r} is not us_equity")
    raw = _text(body, "status", what)
    filled = _filled_qty(body.get("filled_qty"), what)
    state = _state(raw, filled)
    return OrderStatus(
        client_order_id=client_order_id,
        state=state,
        broker_order_id=_text(body, "id", what),
        ticker=_text(body, "symbol", what),
        side=_text(body, "side", what),
        filled_shares=filled,
        avg_price=_avg_price(body.get("filled_avg_price"), what),
        filled_at=_filled_at(body, state, what),
        broker_state=raw,
    )


def _text(body: dict[str, Any], key: str, what: str) -> str:
    value = body.get(key)
    if not isinstance(value, str) or not value:
        raise OrderDataError(f"{what}: {key} is missing or not a string")
    return value


def _filled_qty(value: Any, what: str) -> Decimal:
    if not isinstance(value, str):
        raise OrderDataError(f"{what}: filled_qty is missing or not a string")
    try:
        qty = Decimal(value)
    except InvalidOperation as exc:
        raise OrderDataError(f"{what}: filled_qty {value!r} is not a number") from exc
    if not qty.is_finite() or qty < 0:
        raise OrderDataError(f"{what}: filled_qty {value!r} is not a finite count")
    return qty


def _avg_price(value: Any, what: str) -> float | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise OrderDataError(f"{what}: filled_avg_price is not a string")
    try:
        return float(value)
    except ValueError as exc:
        raise OrderDataError(f"{what}: filled_avg_price {value!r} is not a number") from exc


def _state(raw: str, filled: Decimal) -> OrderState:
    if raw == "filled":
        return OrderState.FILLED
    if raw in _ZERO_FILL_STATES:
        return OrderState.PARTIAL_TERMINAL if filled > 0 else _ZERO_FILL_STATES[raw]
    if raw in _PENDING_STATUSES:
        return OrderState.PENDING
    return OrderState.UNRECOGNISED


def _filled_at(body: dict[str, Any], state: OrderState, what: str) -> datetime | None:
    keys: tuple[str, ...]
    if state is OrderState.FILLED:
        keys = ("filled_at",)
    elif state is OrderState.PARTIAL_TERMINAL:
        keys = ("filled_at", "updated_at")
    else:
        return None
    for key in keys:
        value = body.get(key)
        if value is not None:
            return _timestamp(value, key, what)
    raise OrderDataError(f"{what}: {state.value} order has no {' or '.join(keys)}")


def _timestamp(value: Any, key: str, what: str) -> datetime:
    """An ISO 8601 instant with an offset (``Z`` and 9 fractional digits accepted), in UTC."""
    if not isinstance(value, str):
        raise OrderDataError(f"{what}: {key} is not a string")
    try:
        parsed = datetime.fromisoformat(value)  # 3.11+: "Z", digits beyond 6 truncated
    except ValueError as exc:
        raise OrderDataError(f"{what}: {key} {value!r} is not an ISO 8601 timestamp") from exc
    if parsed.utcoffset() is None:
        raise OrderDataError(f"{what}: {key} {value!r} has no offset")
    try:
        return parsed.astimezone(UTC)
    except OverflowError as exc:  # an instant outside the datetime range once in UTC
        raise OrderDataError(f"{what}: {key} {value!r} is out of range") from exc


def _reason(response: Any) -> str:
    """Broker ``message`` of an error body, else ``HTTP <status>``; never raises."""
    try:
        body = response.json()
    except ValueError:
        body = None
    message = body.get("message") if isinstance(body, dict) else None
    return message if isinstance(message, str) and message else f"HTTP {response.status_code}"
