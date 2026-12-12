"""Tests for the ETF bars disk cache (offline: the inner provider is a fake)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from hedge_fund.adapters.data import etf_cache
from hedge_fund.adapters.data.etf_cache import CachingEtfBars
from tests.etf_bars import FakeEtfBars, synthetic_bars

DATA = synthetic_bars(date(2024, 1, 1), date(2024, 3, 29))
TODAY = date(2024, 4, 1)


def _cache(fake: FakeEtfBars, tmp_path: Path, today: date = TODAY) -> CachingEtfBars:
    return CachingEtfBars(fake, tmp_path / "etf", clock=lambda: today)


def test_a_miss_fetches_and_a_covered_request_is_served_from_disk(tmp_path):
    fake = FakeEtfBars(DATA)
    _cache(fake, tmp_path).bars(["SPY", "SHY"], date(2024, 1, 1), date(2024, 3, 29))

    served = _cache(fake, tmp_path).bars(["SHY"], date(2024, 2, 1), date(2024, 2, 29))

    assert len(fake.calls) == 1
    pd.testing.assert_frame_equal(
        served.closes, DATA.closes.loc["2024-02-01":"2024-02-29", ["SHY"]], check_freq=False
    )
    pd.testing.assert_frame_equal(
        served.opens, DATA.opens.loc["2024-02-01":"2024-02-29", ["SHY"]], check_freq=False
    )


def test_a_wider_request_refetches_over_the_union(tmp_path):
    fake = FakeEtfBars(DATA)
    cache = _cache(fake, tmp_path)
    cache.bars(["SPY", "SHY"], date(2024, 2, 1), date(2024, 2, 29))

    bars = cache.bars(["SPY", "SHY"], date(2024, 1, 15), date(2024, 2, 15))

    assert fake.calls[1] == (("SPY", "SHY"), date(2024, 1, 15), date(2024, 2, 29))
    assert bars.closes.index[-1] == pd.Timestamp("2024-02-15")


def test_the_cache_never_returns_bars_past_the_requested_end(tmp_path):
    fake = FakeEtfBars(DATA)
    cache = _cache(fake, tmp_path)
    cache.bars(["SPY"], date(2024, 1, 1), date(2024, 3, 29))
    end = date(2024, 2, 15)

    from_disk = cache.bars(["SPY"], date(2024, 1, 1), end)
    refetched = _cache(fake, tmp_path, today=date(2024, 1, 10)).bars(
        ["SPY", "QQQ"], date(2024, 1, 1), end
    )

    assert len(fake.calls) == 2
    for bars in (from_disk, refetched):
        assert bars.closes.index[-1] <= pd.Timestamp(end)
        assert bars.opens.index[-1] <= pd.Timestamp(end)


def test_coverage_stops_at_yesterday(tmp_path):
    fake = FakeEtfBars(DATA)
    cache = _cache(fake, tmp_path, today=date(2024, 3, 15))

    cache.bars(["SPY"], date(2024, 1, 1), date(2024, 3, 29))
    cache.bars(["SPY"], date(2024, 1, 1), date(2024, 3, 29))

    assert len(fake.calls) == 2


def test_a_new_ticker_refetches(tmp_path):
    fake = FakeEtfBars(DATA)
    cache = _cache(fake, tmp_path)
    cache.bars(["SPY"], date(2024, 1, 1), date(2024, 1, 31))

    bars = cache.bars(["SPY", "QQQ"], date(2024, 1, 1), date(2024, 1, 31))

    assert len(fake.calls) == 2
    assert list(bars.closes.columns) == ["SPY", "QQQ"]


def test_parquet_files_missing_a_covered_ticker_are_a_miss(tmp_path):
    fake = FakeEtfBars(DATA)
    cache = _cache(fake, tmp_path)
    span = (date(2024, 1, 1), date(2024, 1, 31))
    cache.bars(["SPY", "SHY"], *span)
    # a crash after the parquet writes but before coverage.json: old coverage, new files
    only_spy = FakeEtfBars(DATA).bars(["SPY"], *span)
    only_spy.opens.to_parquet(tmp_path / "etf" / "opens.parquet")
    only_spy.closes.to_parquet(tmp_path / "etf" / "closes.parquet")

    bars = cache.bars(["SPY", "SHY"], *span)

    assert len(fake.calls) == 2
    pd.testing.assert_frame_equal(
        bars.closes, DATA.closes.loc["2024-01-01":"2024-01-31", ["SPY", "SHY"]], check_freq=False
    )


def test_a_refresh_interrupted_between_the_price_files_leaves_a_miss(tmp_path, monkeypatch):
    fake = FakeEtfBars(DATA)
    cache = _cache(fake, tmp_path)
    cache.bars(["SPY"], date(2024, 1, 1), date(2024, 3, 29))
    real = etf_cache.atomic_write

    def interrupted(path, write):
        if path.name == "closes.parquet":
            raise KeyboardInterrupt
        real(path, write)

    monkeypatch.setattr(etf_cache, "atomic_write", interrupted)
    with pytest.raises(KeyboardInterrupt):
        cache.bars(["SPY", "SHY"], date(2024, 1, 1), date(2024, 3, 29))
    monkeypatch.setattr(etf_cache, "atomic_write", real)

    # opens.parquet is new, closes.parquet old: the old coverage must not serve them
    cache.bars(["SPY"], date(2024, 2, 1), date(2024, 2, 29))

    assert len(fake.calls) == 3


def test_a_corrupt_cache_is_a_miss(tmp_path):
    fake = FakeEtfBars(DATA)
    cache = _cache(fake, tmp_path)
    cache.bars(["SPY"], date(2024, 1, 1), date(2024, 1, 31))
    (tmp_path / "etf" / "coverage.json").write_text("not json", encoding="utf-8")

    cache.bars(["SPY"], date(2024, 1, 1), date(2024, 1, 31))

    assert len(fake.calls) == 2
