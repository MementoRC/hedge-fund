"""EtfBarsProvider port: adjusted daily opens and closes of a few ETFs."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import NamedTuple, Protocol

import pandas as pd


class EtfBars(NamedTuple):
    """Opens and closes with the same dates and the same ticker columns."""

    opens: pd.DataFrame
    closes: pd.DataFrame


class EtfBarsProvider(Protocol):
    """Source of daily bars for the static-mix research. Implementations live in adapters/data/."""

    def bars(self, tickers: Sequence[str], start: date, end: date) -> EtfBars:
        """Dividend- and split-adjusted (``auto_adjust``) opens and closes for start..end inclusive.

        Both frames share a tz-naive, sorted, unique DatetimeIndex (the union of the tickers'
        trading days) and have one column per requested ticker, in request order. A missing
        price is NaN, never filled. Raises DataProviderError on vendor or transport failure.
        """
