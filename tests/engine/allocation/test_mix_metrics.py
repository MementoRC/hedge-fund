"""Static-mix metrics against hand-computed values (spec section 8)."""

from __future__ import annotations

import math
from datetime import date, timedelta

import pytest

from hedge_fund.domain.risk import NavPoint
from hedge_fund.engine.allocation.mix_metrics import MixMetrics, excess_returns, mix_metrics

D0 = date(2024, 1, 1)


def _curve(*values: float) -> tuple[NavPoint, ...]:
    return tuple(NavPoint(date=D0 + timedelta(days=i), nav=v) for i, v in enumerate(values))


FLAT = _curve(1.0, 1.0, 1.0, 1.0)


def test_metrics_against_a_flat_risk_free_curve():
    metrics = mix_metrics(_curve(100.0, 110.0, 99.0, 108.9), FLAT)

    excess = [0.1, -0.1, 0.1]
    mean = 0.1 / 3
    std = math.sqrt(sum((x - mean) ** 2 for x in excess) / 2)
    cagr = 1.089 ** (365.25 / 3) - 1
    assert metrics.cagr == pytest.approx(cagr)
    assert metrics.sharpe == pytest.approx(math.sqrt(252) * mean / std)
    assert metrics.sortino == pytest.approx(math.sqrt(252) * mean / math.sqrt(0.01 / 3))
    assert metrics.max_drawdown == pytest.approx(0.1)
    assert metrics.calmar == pytest.approx(cagr / 0.1)


def test_excess_returns_subtract_the_risk_free_returns():
    excess = excess_returns(_curve(100.0, 110.0, 121.0), _curve(1.0, 1.01, 1.0201))

    assert excess.tolist() == pytest.approx([0.09, 0.09])


def test_a_pure_risk_free_stream_has_zero_sharpe_and_no_sortino():
    shy = _curve(1.0, 1.01, 1.0, 1.02)

    metrics = mix_metrics(shy, shy)

    assert metrics.sharpe == 0.0
    assert metrics.sortino is None
    assert metrics.calmar is not None


def test_a_curve_that_never_falls_has_no_calmar():
    metrics = mix_metrics(_curve(1.0, 1.1, 1.2), _curve(1.0, 1.0, 1.0))

    assert metrics == MixMetrics(
        cagr=metrics.cagr, sharpe=metrics.sharpe, sortino=None, max_drawdown=0.0, calmar=None
    )


def test_the_curves_must_share_their_dates():
    shifted = tuple(NavPoint(p.date + timedelta(days=1), p.nav) for p in FLAT)

    with pytest.raises(ValueError, match="same dates"):
        mix_metrics(FLAT, shifted)
