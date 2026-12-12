"""Synthetic ETF bars and a fake EtfBarsProvider for the static-mix tests (never the network)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np
import pandas as pd

from hedge_fund.engine.allocation.rules import TICKERS
from hedge_fund.ports.etf_prices import EtfBars

_DRIFT = np.array([0.0004, 0.0005, 0.0002, 0.0003, 0.0001])
_VOL = np.array([0.012, 0.015, 0.009, 0.010, 0.001])


def synthetic_bars(start: date, end: date, seed: int = 7) -> EtfBars:
    """Business-day random-walk bars for TICKERS: positive, complete and reproducible."""
    index = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    returns = _DRIFT + _VOL * rng.standard_normal((len(index), len(TICKERS)))
    closes = 100 * np.cumprod(1 + returns, axis=0)
    opens = closes * (1 + 0.001 * rng.standard_normal(closes.shape))
    columns = list(TICKERS)
    return EtfBars(
        pd.DataFrame(opens, index=index, columns=columns),
        pd.DataFrame(closes, index=index, columns=columns),
    )


class FakeEtfBars:
    """EtfBarsProvider over fixed bars; records every request."""

    def __init__(self, data: EtfBars) -> None:
        self.data = data
        self.calls: list[tuple[tuple[str, ...], date, date]] = []

    def bars(self, tickers: Sequence[str], start: date, end: date) -> EtfBars:
        self.calls.append((tuple(tickers), start, end))
        index = self.data.closes.index
        rows = (index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))
        columns = list(tickers)
        return EtfBars(self.data.opens.loc[rows, columns], self.data.closes.loc[rows, columns])
