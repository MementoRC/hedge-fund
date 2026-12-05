"""Risk-based long-only weights: inverse volatility and equal risk contribution. Pure."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

ERC_TOLERANCE = 1e-12
ERC_MAX_SWEEPS = 10_000


def trailing_window(returns: ArrayLike, lookback: int) -> NDArray[np.float64]:
    """The last ``lookback`` (>= 2) rows of a days x assets return matrix."""
    history = np.asarray(returns, dtype=np.float64)
    if lookback < 2 or history.ndim != 2 or len(history) < lookback:
        raise ValueError(
            f"need {lookback} >= 2 rows of days x assets returns, got shape {history.shape}"
        )
    return history[-lookback:]


def inverse_vol_weights(returns: ArrayLike, lookback: int) -> NDArray[np.float64]:
    """Weights proportional to 1 / trailing daily-return std (ddof=1), summing to 1."""
    vol = trailing_window(returns, lookback).std(axis=0, ddof=1)
    if not np.all(vol > 0):
        raise ValueError(f"every asset needs a positive volatility over the lookback, got {vol}")
    inverse = 1.0 / vol
    return np.asarray(inverse / inverse.sum(), dtype=np.float64)


def erc_weights(
    cov: ArrayLike, *, tol: float = ERC_TOLERANCE, max_sweeps: int = ERC_MAX_SWEEPS
) -> NDArray[np.float64]:
    """Long-only weights with equal risk contributions ``w_i (cov w)_i``, summing to 1.

    Cyclical coordinate descent (Griveau-Billion, Richard and Roncalli 2013) on
    ``min 0.5 y'Sy - sum(ln y_i) / n``: each coordinate step solves its quadratic exactly,
    and ``w = y / sum(y)``. Converged when a full sweep moves no ``y_i`` by more than ``tol``
    times max(y); ValueError when ``max_sweeps`` sweeps do not get there.
    """
    sigma = _covariance(cov)
    n = len(sigma)
    budget = 1.0 / n
    y: NDArray[Any] = 1.0 / np.sqrt(np.diag(sigma))
    for _ in range(max_sweeps):
        previous = y.copy()
        for i in range(n):
            other = float(sigma[i] @ y) - sigma[i, i] * y[i]
            root = math.sqrt(other * other + 4 * sigma[i, i] * budget)
            y[i] = (root - other) / (2 * sigma[i, i])
        if np.max(np.abs(y - previous)) <= tol * np.max(y):
            return np.asarray(y / y.sum(), dtype=np.float64)
    raise ValueError(f"ERC did not converge within {max_sweeps} sweeps")


def _covariance(cov: ArrayLike) -> NDArray[np.float64]:
    sigma = np.asarray(cov, dtype=np.float64)
    square = sigma.ndim == 2 and sigma.shape[0] == sigma.shape[1] and sigma.size > 0
    if not (square and np.all(np.diag(sigma) > 0) and np.allclose(sigma, sigma.T)):
        raise ValueError(f"need a symmetric covariance with a positive diagonal, got {sigma!r}")
    return sigma
