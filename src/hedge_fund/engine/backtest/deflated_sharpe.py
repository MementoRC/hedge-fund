"""Deflated Sharpe ratio (Bailey and Lopez de Prado 2014). Pure.

Every Sharpe here is per period (daily, not annualised), as the formula requires.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from statistics import NormalDist

import numpy as np
from numpy.typing import ArrayLike

EULER_GAMMA = 0.5772156649015329
_NORMAL = NormalDist()


def return_moments(returns: ArrayLike) -> tuple[float, float, float]:
    """Per-period Sharpe (mean / std, ddof=1), skewness and kurtosis (3 for a normal)."""
    x = np.asarray(returns, dtype=np.float64)
    if x.ndim != 1 or x.size < 3:
        raise ValueError(f"need at least three returns, got shape {x.shape}")
    centred = x - x.mean()
    m2 = float(np.mean(centred**2))
    if m2 == 0:
        raise ValueError("returns have no variance")
    m3 = float(np.mean(centred**3))
    m4 = float(np.mean(centred**4))
    return float(x.mean() / x.std(ddof=1)), m3 / m2**1.5, m4 / m2**2


def expected_max_sharpe(n_trials: int, variance: float) -> float:
    """SR0: expected max Sharpe of ``n_trials`` unskilled trials whose Sharpes have
    ``variance`` (Euler-Mascheroni form)."""
    if n_trials < 2:
        raise ValueError(f"need at least two trials, got {n_trials}")
    first = _NORMAL.inv_cdf(1 - 1 / n_trials)
    second = _NORMAL.inv_cdf(1 - 1 / (n_trials * math.e))
    return math.sqrt(variance) * ((1 - EULER_GAMMA) * first + EULER_GAMMA * second)


def probabilistic_sharpe(
    sharpe: float, benchmark: float, n_obs: int, skew: float, kurtosis: float
) -> float:
    """P(true Sharpe > ``benchmark``) given an observed per-period ``sharpe`` over ``n_obs``."""
    denominator = 1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2
    if denominator <= 0:
        raise ValueError(f"non-positive variance term {denominator} for Sharpe {sharpe}")
    return _NORMAL.cdf((sharpe - benchmark) * math.sqrt(n_obs - 1) / math.sqrt(denominator))


def deflated_sharpe(returns: ArrayLike, trial_sharpes: Sequence[float]) -> float:
    """DSR of ``returns`` against SR0 of all ``trial_sharpes`` (the candidate included)."""
    sharpe, skew, kurtosis = return_moments(returns)
    benchmark = expected_max_sharpe(len(trial_sharpes), statistics.variance(trial_sharpes))
    return probabilistic_sharpe(sharpe, benchmark, np.asarray(returns).size, skew, kurtosis)
