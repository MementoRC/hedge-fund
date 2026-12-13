"""The pre-registered pass rule (spec section 7) as structured verdicts. Pure.

All margins are at matched drawdown, and every ``>=`` is inclusive up to ``_SLACK`` of float
error. A pair that cannot be matched (no SHY share <= 1 reaches the lower drawdown) is not
evaluable: the candidate fails every affected check unless it was never the riskier side,
that is, unless the baseline was the blended side, in which case it passes them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from hedge_fund.engine.allocation.matching import Comparison, Side
from hedge_fund.engine.allocation.mix_metrics import MixMetrics
from hedge_fund.engine.allocation.periods import Period

CAGR_MARGIN = 0.005  # +0.5pp
SHARPE_MARGIN = 0.05
DSR_THRESHOLD = 0.95
DEFAULT_CORE = "G100"
_SLACK = 1e-12
_NEIGHBOUR_COUNT = 2


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool


@dataclass(frozen=True)
class Verdict:
    candidate: str
    period: Period
    passed: bool
    checks: tuple[Check, ...]


def margin_checks(comparison: Comparison) -> tuple[Check, Check, Check]:
    """Matched CAGR >= baseline + 0.5pp, Sharpe >= baseline + 0.05, Calmar >= baseline."""
    matched = _matched(comparison)
    if matched is None:
        won = comparison.blended is Side.BASELINE
        return Check("cagr_margin", won), Check("sharpe_margin", won), Check("calmar", won)
    candidate, baseline = matched
    return (
        Check("cagr_margin", _at_least(candidate.cagr, baseline.cagr + CAGR_MARGIN)),
        Check("sharpe_margin", _at_least(candidate.sharpe, baseline.sharpe + SHARPE_MARGIN)),
        Check("calmar", _at_least(_calmar(candidate), _calmar(baseline))),
    )


def research_verdict(
    candidate: str, vs_g100: Comparison, neighbours: Sequence[Comparison]
) -> Verdict:
    """The three margins vs G100, and at least one neighbour also passing them."""
    if len(neighbours) != _NEIGHBOUR_COUNT:
        raise ValueError(f"expected exactly 2 neighbours, got {len(neighbours)}")
    neighbourhood = any(_passed(margin_checks(neighbour)) for neighbour in neighbours)
    checks = (*margin_checks(vs_g100), Check("neighbourhood", neighbourhood))
    return _verdict(candidate, Period.RESEARCH, checks)


def validation_verdict(
    candidate: str, vs_g100: Comparison, vs_g80: Comparison, dsr: float
) -> Verdict:
    """The three margins vs G100, DSR >= 0.95, and matched CAGR above G80/SHY20's.

    The G80/SHY20 check is a strict ``>`` with no tolerance, per the spec word "beats".
    """
    checks = (
        *margin_checks(vs_g100),
        Check("deflated_sharpe", _at_least(dsr, DSR_THRESHOLD)),
        Check("beats_g80_shy20", _beats(vs_g80)),
    )
    return _verdict(candidate, Period.VALIDATION, checks)


def holdout_verdict(candidate: str, vs_g100: Comparison) -> Verdict:
    """Matched CAGR >= G100's, and max drawdown <= G100's on the RAW (unblended) curves."""
    matched = _matched(vs_g100)
    if matched is None:
        cagr = vs_g100.blended is Side.BASELINE
    else:
        cagr = _at_least(matched[0].cagr, matched[1].cagr)
    drawdown = _at_least(vs_g100.baseline.max_drawdown, vs_g100.candidate.max_drawdown)
    checks = (Check("matched_cagr", cagr), Check("max_drawdown", drawdown))
    return _verdict(candidate, Period.HOLDOUT, checks)


def core_decision(verdicts: Sequence[Verdict]) -> tuple[str, ...]:
    """Every passing candidate (the owner chooses among several), or G100 when none pass."""
    passed = tuple(verdict.candidate for verdict in verdicts if verdict.passed)
    return passed or (DEFAULT_CORE,)


def _beats(comparison: Comparison) -> bool:
    matched = _matched(comparison)
    if matched is None:
        return comparison.blended is Side.BASELINE
    return matched[0].cagr > matched[1].cagr


def _matched(comparison: Comparison) -> tuple[MixMetrics, MixMetrics] | None:
    if comparison.matched_candidate is None or comparison.matched_baseline is None:
        return None
    return comparison.matched_candidate, comparison.matched_baseline


def _calmar(metrics: MixMetrics) -> float:
    """No drawdown at all ranks above any finite Calmar."""
    return math.inf if metrics.calmar is None else metrics.calmar


def _at_least(value: float, bound: float) -> bool:
    return value >= bound - _SLACK


def _passed(checks: Sequence[Check]) -> bool:
    return all(check.passed for check in checks)


def _verdict(candidate: str, period: Period, checks: tuple[Check, ...]) -> Verdict:
    return Verdict(candidate, period, _passed(checks), checks)
