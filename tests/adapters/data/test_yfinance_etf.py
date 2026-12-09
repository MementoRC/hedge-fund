"""Tests for the yfinance ETF bars source (offline: yf.download is injected)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pandas as pd
import pytest

from hedge_fund.adapters.data.yfinance_etf import YFinanceEtfBars
from hedge_fund.ports.data import DataProviderError

STAMPS = ["2024-06-06", "2024-06-07", "2024-06-07", "2024-06-11", "2024-06-12"]


class FakeDownload:
    """Stand-in for yf.download that records its calls."""

    def __init__(self, frame: pd.DataFrame | None = None, error: Exception | None = None):
        self.frame = frame
        self.error = error
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, tickers: list[str], **kwargs: Any) -> pd.DataFrame | None:
        self.calls.append((tickers, kwargs))
        if self.error is not None:
            raise self.error
        return self.frame


def _raw() -> pd.DataFrame:
    index = pd.DatetimeIndex(STAMPS).tz_localize("America/New_York")
    return pd.DataFrame(
        {
            ("Close", "SHY"): [80.0, 81.0, 82.0, 83.0, 84.0],
            ("Close", "SPY"): [500.0, 501.0, 502.0, 503.0, 504.0],
            ("Open", "SHY"): [79.0, 80.0, 81.0, 82.0, 83.0],
            ("Open", "SPY"): [499.0, 500.0, 501.0, 502.0, 503.0],
            ("Volume", "SPY"): [1.0] * 5,
        },
        index=index,
    )


def _bars(fake: FakeDownload, tickers=("SPY", "SHY", "QQQ")):
    source = YFinanceEtfBars(download=fake, clock=lambda: date(2024, 6, 12))
    return source.bars(list(tickers), date(2024, 6, 6), date(2024, 6, 12))


def test_bars_are_adjusted_naive_unique_and_in_request_order():
    fake = FakeDownload(_raw())

    bars = _bars(fake)

    expected = pd.DatetimeIndex(["2024-06-06", "2024-06-07", "2024-06-11"])
    assert bars.opens.index.equals(expected)  # duplicate kept last, today's bar dropped
    assert bars.closes.index.equals(expected)
    assert list(bars.opens.columns) == ["SPY", "SHY", "QQQ"]
    assert bars.closes.loc["2024-06-07", "SPY"] == 502.0
    assert bars.opens.loc["2024-06-11", "SHY"] == 82.0
    assert bars.closes["QQQ"].isna().all()  # missing stays NaN, never filled
    tickers, kwargs = fake.calls[0]
    assert tickers == ["SPY", "SHY", "QQQ"]
    assert kwargs["auto_adjust"] is True
    assert kwargs["end"] == date(2024, 6, 12) + timedelta(days=1)


def test_a_vendor_failure_is_a_data_provider_error():
    with pytest.raises(DataProviderError, match="download failed"):
        _bars(FakeDownload(error=RuntimeError("boom")))


@pytest.mark.parametrize("frame", [None, pd.DataFrame()])
def test_no_bars_is_an_error(frame):
    with pytest.raises(DataProviderError, match="no bars"):
        _bars(FakeDownload(frame))


def test_flat_columns_are_an_error():
    flat = pd.DataFrame({"Open": [1.0], "Close": [1.0]}, index=pd.DatetimeIndex(["2024-06-06"]))

    with pytest.raises(DataProviderError, match=r"\(field, ticker\) columns"):
        _bars(FakeDownload(flat))


def test_a_missing_field_is_an_error():
    with pytest.raises(DataProviderError, match="lack Open"):
        _bars(FakeDownload(_raw().drop(columns="Open", level=0)))


def test_auto_adjust_false_is_passed_to_the_download_and_reads_open_and_close() -> None:
    fake = FakeDownload(_raw())
    source = YFinanceEtfBars(download=fake, clock=lambda: date(2024, 6, 12), auto_adjust=False)

    bars = source.bars(["SPY"], date(2024, 6, 6), date(2024, 6, 12))

    _, kwargs = fake.calls[0]
    assert kwargs["auto_adjust"] is False
    assert kwargs["actions"] is False
    assert bars.closes.loc["2024-06-07", "SPY"] == 502.0
    assert bars.opens.loc["2024-06-11", "SPY"] == 502.0


def test_the_default_stays_adjusted() -> None:
    fake = FakeDownload(_raw())

    YFinanceEtfBars(download=fake, clock=lambda: date(2024, 6, 12)).bars(
        ["SPY"], date(2024, 6, 6), date(2024, 6, 12)
    )

    assert fake.calls[0][1]["auto_adjust"] is True


def test_a_clock_of_as_of_plus_one_day_keeps_the_as_of_bar() -> None:
    as_of = date(2024, 6, 12)

    def last_bar(today: date) -> date:
        source = YFinanceEtfBars(
            download=FakeDownload(_raw()), clock=lambda: today, auto_adjust=False
        )
        return source.bars(["SPY"], date(2024, 6, 6), as_of).closes.index[-1].date()

    assert last_bar(as_of + timedelta(days=1)) == as_of
    assert last_bar(as_of) == date(2024, 6, 11)  # a clock of as_of would drop the as_of bar
