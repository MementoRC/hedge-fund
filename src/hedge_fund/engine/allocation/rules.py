"""The pre-registered candidates and baselines of the static-mix spec (sections 3, 4). Pure.

FIXED list: nothing may be added after research results are seen.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from hedge_fund.engine.allocation.backtest import WeightRule
from hedge_fund.engine.allocation.risk_weights import (
    erc_weights,
    inverse_vol_weights,
    trailing_window,
)

TICKERS: tuple[str, ...] = ("SPY", "QQQ", "TLT", "GLD", "SHY")


def fixed_rule(name: str, weights: Mapping[str, float], *, rebalance: bool = True) -> WeightRule:
    """Constant target weights over TICKERS; an absent ticker weighs 0."""
    vector = np.array([weights.get(ticker, 0.0) for ticker in TICKERS], dtype=np.float64)
    return WeightRule(name, 0, lambda _history: vector.copy(), rebalance)


def inverse_vol_rule(name: str, lookback: int) -> WeightRule:
    return WeightRule(name, lookback, lambda history: inverse_vol_weights(history, lookback))


def erc_rule(name: str, lookback: int) -> WeightRule:
    return WeightRule(name, lookback, lambda history: _erc(history, lookback))


def _erc(history: NDArray[np.float64], lookback: int) -> NDArray[np.float64]:
    return erc_weights(np.cov(trailing_window(history, lookback), rowvar=False))


CANDIDATES: tuple[WeightRule, ...] = (
    inverse_vol_rule("IV5", 252),
    erc_rule("ERC5", 252),
    inverse_vol_rule("IV5-126", 126),
    inverse_vol_rule("IV5-504", 504),
    erc_rule("ERC5-126", 126),
    erc_rule("ERC5-504", 504),
)
NEIGHBOURS: Mapping[str, tuple[str, str]] = {
    "IV5": ("IV5-126", "IV5-504"),
    "ERC5": ("ERC5-126", "ERC5-504"),
}
G100 = fixed_rule("G100", {"SPY": 0.25, "TLT": 0.25, "GLD": 0.25, "SHY": 0.25})
G80_SHY20 = fixed_rule("G80/SHY20", {"SPY": 0.2, "TLT": 0.2, "GLD": 0.2, "SHY": 0.4})
BASELINES: tuple[WeightRule, ...] = (
    G100,
    G80_SHY20,
    fixed_rule("EW5", dict.fromkeys(TICKERS, 0.2)),
    fixed_rule("QQQ-BH", {"QQQ": 1.0}, rebalance=False),
    fixed_rule("SPY-BH", {"SPY": 1.0}, rebalance=False),
)
