"""EtfBarsProvider backed by yf.download; ``auto_adjust`` (default True) picks adjusted or raw bars."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date, timedelta

import pandas as pd
import yfinance as yf

from hedge_fund.adapters.data._clock import market_today
from hedge_fund.adapters.data.yfinance_provider import Download
from hedge_fund.ports.data import DataProviderError
from hedge_fund.ports.etf_prices import EtfBars


class YFinanceEtfBars:
    """Daily opens and closes from Yahoo Finance.

    ``auto_adjust=True`` (the default) gives dividend- and split-adjusted bars. With False the
    "Open" and "Close" columns are split-adjusted but not dividend-adjusted ("Adj Close" is
    ignored): what an account that simulates no dividends earns. ``download`` is yf.download,
    injectable so tests never touch the network. Bars dated on or after the clock's today (New
    York's date by default) are dropped, so an unfinished session never enters the cache.
    Missing prices stay NaN.
    """

    def __init__(
        self,
        download: Download = yf.download,
        clock: Callable[[], date] = market_today,
        *,
        auto_adjust: bool = True,
    ) -> None:
        self._download = download
        self._clock = clock
        self._auto_adjust = auto_adjust

    def bars(self, tickers: Sequence[str], start: date, end: date) -> EtfBars:
        requested = list(tickers)
        try:
            raw = self._download(
                requested,
                start=start,
                end=end + timedelta(days=1),
                auto_adjust=self._auto_adjust,
                actions=False,
                progress=False,
                multi_level_index=True,
            )
        except Exception as exc:
            raise DataProviderError(f"yfinance download failed for {requested}: {exc}") from exc
        if raw is None or raw.empty:
            raise DataProviderError(f"yfinance returned no bars for {requested}")
        if not isinstance(raw.columns, pd.MultiIndex):
            raise DataProviderError("expected yfinance (field, ticker) columns")
        today = pd.Timestamp(self._clock())
        return EtfBars(
            _field(raw, "Open", requested, today), _field(raw, "Close", requested, today)
        )


def _field(raw: pd.DataFrame, field: str, tickers: list[str], today: pd.Timestamp) -> pd.DataFrame:
    if field not in raw.columns.get_level_values(0):
        raise DataProviderError(f"yfinance bars lack {field}")
    frame = raw[field]
    index = pd.DatetimeIndex(frame.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    frame = frame.set_axis(index.normalize(), axis=0)
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    frame = frame.loc[frame.index < today]
    return frame.reindex(columns=tickers).astype("float64").rename_axis(index=None, columns=None)
