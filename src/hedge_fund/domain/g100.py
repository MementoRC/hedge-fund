"""G100 paper book types: the run report, its legs and tracking block, and the book's constants.

The planner reuses ``Order`` / ``OrderPlan`` (``domain.orders``) and the guards reuse
``Violation`` (``domain.risk``); nothing here validates itself.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum

from hedge_fund.domain.execution import OrderRequest, SubmitStatus
from hedge_fund.domain.orders import Holding, OrderPlan
from hedge_fund.domain.risk import Violation

G100_TICKERS: tuple[str, ...] = ("SPY", "TLT", "GLD", "SHY")  # also the simulation's column order
TARGETS: Mapping[str, float] = dict.fromkeys(G100_TICKERS, 0.25)

MIN_ORDER_USD = 100.0  # an order worth less is skipped (SKIPPED_MIN_ORDER)
MIN_EQUITY_USD = 50_000.0  # below this pre-trade equity the run is refused
MAX_PRICE_WEIGHT = 0.01  # one share of the priciest ETF / equity above this is refused
WEIGHT_TOLERANCE = 0.02  # post-trade weight within +-2pp of target
MAX_ORDER_WEIGHT = 0.30  # no single order above 30% of equity
LATE_AFTER_WEEKDAYS = 3  # a delay above this is late: --late is needed to submit
TRACKED_WITHIN_WEEKDAYS = 1  # a delay above this leaves the run out of NAV and tracking
MIN_TRACKED_POINTS = 6  # tracking error is reported from this many tracked points on

SKIPPED_MIN_ORDER = "below-min-order"

G100_KEY_ID_ENV = "G100_APCA_API_KEY_ID"
G100_SECRET_KEY_ENV = "G100_APCA_API_SECRET_KEY"  # noqa: S105  # nosec B105 (env var name, not a secret)

EXCLUDED_LATE = "tracking_excluded: the run is more than 1 weekday after as_of"
EXCLUDED_INCEPTION = "no tracked history: this run is (or would be) the inception cycle"


class G100Status(StrEnum):
    """How one G100 run ended.

    NO_TRADES: the plan is empty after truncation and the MIN_ORDER_USD skips. SUBMITTED also
    covers a run whose legs were all REJECTED. WINDOW_CLOSED, NO_TTY and
    PRICE_TOO_HIGH_FOR_FLOOR are refusals with their own status; every other refusal is ERROR.
    """

    SUBMITTED = "submitted"
    NO_TRADES = "no-trades"
    DECLINED = "declined"
    VETOED = "vetoed"
    DRY_RUN = "dry-run"
    ERROR = "error"
    INTERRUPTED = "interrupted"
    WINDOW_CLOSED = "window-closed"
    NO_TTY = "no-tty"
    PRICE_TOO_HIGH_FOR_FLOOR = "price-too-high-for-floor"


class Approval(StrEnum):
    """The console approval of a run's plan."""

    APPROVED = "approved"
    DECLINED = "declined"
    NOT_ASKED = "not-asked"


@dataclass(frozen=True)
class G100Leg:
    """One planned order and what became of it; ``status`` None means not sent."""

    request: OrderRequest
    status: SubmitStatus | None
    broker_order_id: str | None
    reason: str | None


@dataclass(frozen=True)
class TrackingExcluded:
    """``tracking: excluded`` with its reason; the inception run records its as_of and equity."""

    reason: str
    inception_as_of: date | None
    inception_equity: float | None


@dataclass(frozen=True)
class G100Tracking:
    """The tracking block (spec 4.4): the paper book against the simulated G100.

    ``sim_nav`` is the simulated NAV at as_of x inception equity; ``tracking_error`` is None
    below MIN_TRACKED_POINTS tracked points; ``weight_drift`` and ``residual_cash_weight`` are
    pre-trade; ``slippage`` maps the client_order_id of each recorded fill of the previous
    submitted cycle, whichever run settled it, to ``side_sign x (avg_price / ref_price - 1)``.
    """

    inception_as_of: date
    inception_equity: float
    sim_nav: float
    paper_nav: float
    tracking_diff: float
    tracking_error: float | None
    weight_drift: Mapping[str, float]
    residual_cash_weight: float
    slippage: Mapping[str, float]
    mean_slippage: float | None


@dataclass(frozen=True)
class G100Report:
    """One G100 run (spec 4.2). Instants are tz-aware UTC; ``as_of`` is None when the run
    stopped before it was resolved. ``failed_stage`` and ``error`` (``"<Type>: <message>"``)
    are set only for a run that raised.
    """

    status: G100Status
    as_of: date | None
    started_at: datetime
    finished_at: datetime
    dry_run: bool
    late: bool
    tracking_excluded: bool
    delay_weekdays: int | None
    pre_trade_equity: float | None
    equity_observed_at: datetime | None
    holdings: tuple[Holding, ...]
    reference_prices: Mapping[str, float]
    planned_orders: OrderPlan | None
    orders: tuple[G100Leg, ...]
    planned_client_order_ids: tuple[str, ...]
    execution_interrupted: bool
    violations: tuple[Violation, ...]
    approval: Approval
    tracking: G100Tracking | TrackingExcluded | None
    failed_stage: str | None
    error: str | None
