"""Tests for the EtfBarsProvider port."""

from datetime import date

from hedge_fund.ports.etf_prices import EtfBars, EtfBarsProvider
from tests.etf_bars import FakeEtfBars, synthetic_bars


def test_fake_bars_satisfy_the_port():
    provider: EtfBarsProvider = FakeEtfBars(synthetic_bars(date(2024, 1, 1), date(2024, 1, 31)))

    bars = provider.bars(["SHY", "SPY"], date(2024, 1, 2), date(2024, 1, 5))

    assert isinstance(bars, EtfBars)
    assert list(bars.opens.columns) == list(bars.closes.columns) == ["SHY", "SPY"]
    assert bars.opens.index.equals(bars.closes.index)
    assert len(bars.closes) == 4
