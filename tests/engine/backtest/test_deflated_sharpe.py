"""Deflated Sharpe ratio against Bailey and Lopez de Prado (2014) and hand moments."""

from __future__ import annotations

import math
from statistics import NormalDist

import pytest

from hedge_fund.engine.backtest.deflated_sharpe import (
    deflated_sharpe,
    expected_max_sharpe,
    probabilistic_sharpe,
    return_moments,
)


def test_moments_by_hand():
    # deviations -1, -1, -1, 3: m2 = 3, m3 = 6, m4 = 21; sample std = 2
    sharpe, skew, kurtosis = return_moments([0.0, 0.0, 0.0, 4.0])

    assert sharpe == pytest.approx(0.5)
    assert skew == pytest.approx(6 / 3**1.5)
    assert kurtosis == pytest.approx(21 / 9)


def test_moments_need_three_returns():
    with pytest.raises(ValueError, match="at least three returns"):
        return_moments([0.01, 0.02])


def test_moments_need_variance():
    with pytest.raises(ValueError, match="no variance"):
        return_moments([0.01, 0.01, 0.01])


def test_expected_max_sharpe_matches_the_paper_example():
    # N = 100 trials, V[SR] = 0.5 annualised over 250 days -> SR0 ~ 0.1132 per day
    assert expected_max_sharpe(100, 0.5 / 250) == pytest.approx(0.1132, abs=1e-4)


def test_expected_max_sharpe_needs_two_trials():
    with pytest.raises(ValueError, match="at least two trials"):
        expected_max_sharpe(1, 0.1)


def test_deflated_sharpe_matches_the_paper_example():
    # SR 2.5 annualised, T = 1250 days, skew -3, kurtosis 10 -> DSR ~ 0.9004
    sharpe = 2.5 / math.sqrt(250)
    benchmark = expected_max_sharpe(100, 0.5 / 250)

    assert probabilistic_sharpe(sharpe, benchmark, 1250, -3.0, 10.0) == pytest.approx(
        0.9004, abs=1e-3
    )


def test_a_sharpe_equal_to_its_benchmark_is_a_coin_flip():
    assert probabilistic_sharpe(0.1, 0.1, 100, 0.0, 3.0) == pytest.approx(0.5)


def test_a_non_positive_variance_term_raises():
    with pytest.raises(ValueError, match="non-positive variance term"):
        probabilistic_sharpe(0.5, 0.0, 100, 10.0, 1.0)


def test_deflated_sharpe_of_a_symmetric_two_point_series():
    returns = [-0.01, 0.012] * 50  # mean 0.001, deviations +-0.011: skew 0, kurtosis 1
    trials = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]  # sample variance 0.00035
    sharpe = 0.001 / (0.011 * math.sqrt(100 / 99))
    expected = NormalDist().cdf((sharpe - expected_max_sharpe(6, 0.00035)) * math.sqrt(99))

    assert deflated_sharpe(returns, trials) == pytest.approx(expected)
