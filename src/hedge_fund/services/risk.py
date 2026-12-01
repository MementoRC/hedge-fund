"""Layer 5 risk check: approve or reject a proposed target book as a whole."""

from __future__ import annotations

import math

import pandas as pd

from hedge_fund.domain.portfolio import TargetPortfolio
from hedge_fund.domain.risk import LatchPoint, LatchState, NavHistory, RiskFit, RiskVerdict
from hedge_fund.domain.snapshot import PriceSnapshot
from hedge_fund.engine.portfolio.fit_limits import DEFAULT_MARGIN, fit_to_risk_limits
from hedge_fund.engine.portfolio.risk_model import DEFAULT_RISK, RiskParams, validate_risk_params
from hedge_fund.engine.risk.breakers import (
    DEFAULT_BREAKERS,
    BreakerParams,
    check_breakers,
    drawdown_latch,
    validate_breakers,
)
from hedge_fund.engine.risk.factor_model import decompose, empty_breakdown, fit_factor_model
from hedge_fund.engine.risk.limits import (
    DEFAULT_LIMITS,
    RiskLimits,
    check_exposures,
    check_risk,
    validate_limits,
)
from hedge_fund.engine.risk.veto import assess
from hedge_fund.services.portfolio import naive_dates, validate_benchmark_end


def assess_portfolio(
    target: TargetPortfolio,
    snapshot: PriceSnapshot,
    benchmark: pd.Series,
    *,
    nav: NavHistory = (),
    latch: LatchState | None = None,
    limits: RiskLimits = DEFAULT_LIMITS,
    breakers: BreakerParams = DEFAULT_BREAKERS,
    risk: RiskParams = DEFAULT_RISK,
) -> RiskVerdict:
    """Breakers, factor model, limit checks -> one verdict; ``target`` is only read.

    The factor model is fitted on every name in ``snapshot`` (skipped for an empty book,
    which gets a zero breakdown). Raises ValueError when ``target`` and ``snapshot``
    disagree on ``as_of``, when ``benchmark`` (tz-normalised) does not end on the snapshot's
    last date, on duplicate book tickers, on a non-finite position weight or beta, on a
    position sector that differs from the snapshot's, on a NAV history ending after
    ``as_of`` or malformed, or on any invalid param set (all checked up front, even for an
    empty book); factor-model errors (zero benchmark variance, too few usable days)
    propagate. ``latch`` is ``drawdown_latch`` over the same snapshots as ``nav`` (the cycle
    passes it); without one it is replayed from ``nav`` as a book that is never flat, so a
    trip never re-arms.
    """
    benchmark = naive_dates(benchmark)
    validate_book_inputs(target, snapshot, benchmark, nav)
    validate_limits(limits)
    validate_breakers(breakers)
    validate_risk_params(risk)
    if latch is None:  # flatness unknown: a never-flat book, whose latch never re-arms
        latch = drawdown_latch(
            tuple(LatchPoint(date=p.date, nav=p.nav, is_flat=False) for p in nav), params=breakers
        )
    state = check_breakers(nav, latch, params=breakers)
    weights = {p.ticker: p.weight for p in target.positions}
    if weights:
        model = fit_factor_model(snapshot.closes, benchmark, snapshot.sectors, params=risk)
        breakdown = decompose(model, weights)
    else:
        breakdown = empty_breakdown()
    violations = check_exposures(target, limits=limits) + check_risk(breakdown, limits=limits)
    return assess(target.as_of, violations, breakdown, state)


def fit_portfolio(
    target: TargetPortfolio,
    snapshot: PriceSnapshot,
    benchmark: pd.Series,
    *,
    limits: RiskLimits = DEFAULT_LIMITS,
    risk: RiskParams = DEFAULT_RISK,
    margin: float = DEFAULT_MARGIN,
) -> tuple[TargetPortfolio, RiskFit]:
    """``target`` scaled down to the ``vol`` and ``name_risk`` limits before the risk check.

    Fits the same factor model ``assess_portfolio`` fits, so the two measure alike; the
    verdict stays the backstop. Raises ValueError on the inputs ``assess_portfolio`` rejects
    (without the NAV ones) and on invalid limits, risk params or margin.
    """
    benchmark = naive_dates(benchmark)
    validate_book_inputs(target, snapshot, benchmark, ())
    validate_limits(limits)
    validate_risk_params(risk)
    if not 0.0 <= margin < 1.0:
        raise ValueError(f"margin must be in [0, 1), got {margin!r}")
    if not target.positions:
        return target, RiskFit(scale=1.0, clipped=(), fits=True)
    model = fit_factor_model(snapshot.closes, benchmark, snapshot.sectors, params=risk)
    return fit_to_risk_limits(target, model, limits=limits, margin=margin)


def validate_book_inputs(
    target: TargetPortfolio, snapshot: PriceSnapshot, benchmark: pd.Series, nav: NavHistory
) -> None:
    """Cross-input checks for ``assess_portfolio``; ``benchmark`` may be tz-aware."""
    if target.as_of != snapshot.as_of:
        raise ValueError(
            f"target as_of {target.as_of} differs from snapshot as_of {snapshot.as_of}"
        )
    validate_benchmark_end(snapshot, benchmark)
    tickers = [p.ticker for p in target.positions]
    duplicates = sorted({t for t in tickers if tickers.count(t) > 1})
    if duplicates:
        raise ValueError(f"duplicate book tickers: {', '.join(map(repr, duplicates))}")
    for p in target.positions:
        for field in ("weight", "beta"):
            value = getattr(p, field)
            if not math.isfinite(value):
                raise ValueError(f"{p.ticker!r} {field} must be finite, got {value!r}")
        expected = snapshot.sectors.get(p.ticker)
        if expected is not None and expected != p.sector:
            raise ValueError(
                f"{p.ticker!r} sector {p.sector!r} differs from the snapshot's {expected!r}"
            )
    if nav and nav[-1].date > target.as_of:
        raise ValueError(f"NAV history ends on {nav[-1].date}, after as_of {target.as_of}")
