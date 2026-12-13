"""Equal-drawdown comparison: blend the higher-drawdown curve with SHY (spec section 6). Pure."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray

from hedge_fund.domain.risk import NavHistory, NavPoint
from hedge_fund.engine.allocation.mix_metrics import MixMetrics, mix_metrics
from hedge_fund.engine.backtest.metrics import daily_returns, max_drawdown

MATCH_STEP = 0.01


class Side(StrEnum):
    CANDIDATE = "candidate"
    BASELINE = "baseline"


@dataclass(frozen=True)
class DrawdownMatch:
    """The smallest SHY share ``s`` and the blended curve; both None when not matchable."""

    s: float | None
    nav: NavHistory | None


@dataclass(frozen=True)
class Comparison:
    """A candidate against a baseline over the same dates.

    ``candidate``/``baseline`` are raw metrics; ``blended`` is the higher-drawdown side that
    was mixed with SHY at share ``s``; ``matched_*`` are the metrics of the matched pair, None
    when no ``s <= 1`` reaches the lower drawdown.
    """

    candidate: MixMetrics
    baseline: MixMetrics
    blended: Side
    s: float | None
    matched_candidate: MixMetrics | None
    matched_baseline: MixMetrics | None


def match_drawdown(
    high: NavHistory, low: NavHistory, shy: NavHistory, *, step: float = MATCH_STEP
) -> DrawdownMatch:
    """Smallest s on the ``step`` grid in [0, 1] whose blend has max DD <= max DD of ``low``.

    The blend is ``(1 - s) * high + s * shy`` on daily returns (rebalanced daily, no cost),
    starting at 1.0 on high's first date.
    """
    steps = round(1 / step)
    if steps < 1 or not math.isclose(steps * step, 1.0):
        raise ValueError(f"step must divide 1, got {step}")
    target = max_drawdown(low)
    if max_drawdown(high) <= target:
        return DrawdownMatch(0.0, high)
    if [point.date for point in high] != [point.date for point in shy]:
        raise ValueError("the curve and SHY must have the same dates")
    high_returns = np.asarray(daily_returns(high), dtype=np.float64)
    shy_returns = np.asarray(daily_returns(shy), dtype=np.float64)
    for k in range(1, steps + 1):
        s = k / steps
        blended = 1 + (1 - s) * high_returns + s * shy_returns
        values: NDArray[Any] = np.cumprod(np.concatenate(([1.0], blended)))
        if _drawdown(values) <= target:
            nav = tuple(
                NavPoint(point.date, float(value))
                for point, value in zip(high, values, strict=True)
            )
            return DrawdownMatch(s, nav)
    return DrawdownMatch(None, None)


def compare(
    candidate: NavHistory, baseline: NavHistory, shy: NavHistory, *, step: float = MATCH_STEP
) -> Comparison:
    """Match the pair's drawdowns with SHY and measure both sides; ``shy`` is also the rf."""
    raw_candidate, raw_baseline = mix_metrics(candidate, shy), mix_metrics(baseline, shy)
    riskier = raw_candidate.max_drawdown >= raw_baseline.max_drawdown
    side = Side.CANDIDATE if riskier else Side.BASELINE
    high, low = (candidate, baseline) if riskier else (baseline, candidate)
    match = match_drawdown(high, low, shy, step=step)
    if match.nav is None:
        return Comparison(raw_candidate, raw_baseline, side, None, None, None)
    blended = mix_metrics(match.nav, shy)
    if riskier:
        return Comparison(raw_candidate, raw_baseline, side, match.s, blended, raw_baseline)
    return Comparison(raw_candidate, raw_baseline, side, match.s, raw_candidate, blended)


def _drawdown(values: NDArray[Any]) -> float:
    return float(np.max(1 - values / np.maximum.accumulate(values)))
