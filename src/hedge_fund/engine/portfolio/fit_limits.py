"""Pre-check scale-down: shrink a proposed book until ``vol`` and ``name_risk`` fit their limits.

Pure. It measures with the risk check's own computation (``decompose`` on the same factor
model, ``check_exposures`` and ``check_risk`` against the same limits), so the two cannot
diverge. The optimizer has no such constraint; this pass only ever shrinks weights, never
loosens a limit, and leaves the risk engine as the backstop: a book it cannot fit is still
returned and the veto decides.
"""

from __future__ import annotations

import dataclasses
import math

from hedge_fund.domain.portfolio import Position, TargetPortfolio
from hedge_fund.domain.risk import RiskFit
from hedge_fund.domain.shortlist import Side
from hedge_fund.engine.risk.factor_model import FactorModel, decompose
from hedge_fund.engine.risk.limits import (
    DEFAULT_LIMITS,
    RiskLimits,
    check_exposures,
    check_risk,
    validate_limits,
)

DEFAULT_MARGIN = 0.02
MAX_ITERATIONS = 50
_MAX_STEP = 0.99  # every clip shrinks a name by at least 1%, so the loop always makes progress


def fit_to_risk_limits(
    target: TargetPortfolio,
    model: FactorModel,
    *,
    limits: RiskLimits = DEFAULT_LIMITS,
    margin: float = DEFAULT_MARGIN,
) -> tuple[TargetPortfolio, RiskFit]:
    """``target`` shrunk to ``name_risk`` and ``vol`` limits tightened by ``margin``.

    ``name_risk`` is a signed share of total variance, so a name over
    ``limit * (1 - margin)`` is shrunk by ``sqrt(goal / share)`` (at least 1%) and the book
    re-measured, for at most ``MAX_ITERATIONS`` rounds; shares are scale-free, so a book
    with too few names cannot reach the goal. Then the whole book is scaled by
    ``min(1, limit * (1 - margin) / vol)``, which multiplies ``vol`` by exactly that factor.

    A book with nothing to do, no positions or an unassessable name comes back as the same
    object. The result's ``fits`` says whether the adjusted book would clear the whole risk
    check; if not (or if a clip broke another limit) it is returned anyway. Raises ValueError
    on invalid limits or a ``margin`` outside [0, 1).
    """
    validate_limits(limits)
    if not 0.0 <= margin < 1.0:
        raise ValueError(f"margin must be in [0, 1), got {margin!r}")
    weights = {p.ticker: p.weight for p in target.positions}
    breakdown = decompose(model, weights)
    if not weights or breakdown.unassessed:
        return target, RiskFit(scale=1.0, clipped=(), fits=_clears(target, model, limits))
    clipped = _clip_names(weights, model, limits.name_risk * (1 - margin))
    vol = decompose(model, weights).total_vol
    scale = min(1.0, limits.vol * (1 - margin) / vol) if vol > 0 else 1.0
    if scale < 1.0:
        weights = {t: w * scale for t, w in weights.items()}
    if not clipped and scale == 1.0:
        return target, RiskFit(scale=1.0, clipped=(), fits=_clears(target, model, limits))
    ratio = decompose(model, weights).total_vol / breakdown.total_vol
    fitted = _rebuild(target, weights, vol_ratio=ratio)
    fit = RiskFit(scale=scale, clipped=tuple(sorted(clipped)), fits=_clears(fitted, model, limits))
    return fitted, fit


def _clip_names(weights: dict[str, float], model: FactorModel, goal: float) -> set[str]:
    """Shrink, in place, every name whose variance share exceeds ``goal``; the clipped names."""
    clipped: set[str] = set()
    for _ in range(MAX_ITERATIONS):
        over = {t: s for t, s in decompose(model, weights).by_name.items() if s > goal}
        if not over:
            break
        for ticker, share in over.items():
            weights[ticker] *= min(math.sqrt(goal / share), _MAX_STEP)
            clipped.add(ticker)
    return clipped


def _clears(target: TargetPortfolio, model: FactorModel, limits: RiskLimits) -> bool:
    """True when the whole risk check (exposures and risk limits) would approve ``target``."""
    breakdown = decompose(model, {p.ticker: p.weight for p in target.positions})
    return not (check_exposures(target, limits=limits) or check_risk(breakdown, limits=limits))


def _rebuild(
    target: TargetPortfolio, weights: dict[str, float], *, vol_ratio: float
) -> TargetPortfolio:
    """``target`` with new weights: canonical order, statistics re-derived.

    ``expected_vol`` comes from the optimizer's covariance, which is not at hand, so it is
    scaled by the factor-model vol ratio.
    """
    positions = sorted(
        (dataclasses.replace(p, weight=weights[p.ticker]) for p in target.positions),
        key=_order,
    )
    return dataclasses.replace(
        target,
        positions=tuple(positions),
        gross=sum(abs(p.weight) for p in positions),
        net=sum(p.weight for p in positions),
        beta=sum(p.beta * p.weight for p in positions),
        expected_vol=target.expected_vol * vol_ratio,
    )


def _order(position: Position) -> tuple[bool, float, str]:
    return (position.side is not Side.LONG, -abs(position.weight), position.ticker)
