"""Risk weights against hand-computed answers."""

from __future__ import annotations

import numpy as np
import pytest

from hedge_fund.engine.allocation.risk_weights import (
    erc_weights,
    inverse_vol_weights,
    trailing_window,
)

VOL = np.array([0.1, 0.2, 0.3])
CORR = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.4], [0.2, 0.4, 1.0]])
CORRELATED = CORR * np.outer(VOL, VOL)


def test_inverse_vol_weights_by_hand():
    # the first row is outside the 3-day lookback; std(ddof=1) is 0.01 and 0.02
    returns = [[5.0, -5.0], [0.01, 0.02], [-0.01, -0.02], [0.0, 0.0]]

    assert inverse_vol_weights(returns, 3).tolist() == pytest.approx([2 / 3, 1 / 3])


def test_trailing_window_keeps_the_last_rows():
    returns = np.arange(8.0).reshape(4, 2)

    assert trailing_window(returns, 2).tolist() == [[4.0, 5.0], [6.0, 7.0]]


@pytest.mark.parametrize(
    ("returns", "lookback"),
    [([[0.01, 0.02]] * 2, 3), ([[0.01]] * 3, 1), ([0.01, 0.02, 0.03], 2)],
)
def test_the_window_needs_enough_rows_of_a_matrix(returns, lookback):
    with pytest.raises(ValueError, match="rows of days x assets"):
        trailing_window(returns, lookback)


def test_a_flat_asset_has_no_inverse_vol():
    with pytest.raises(ValueError, match="positive volatility"):
        inverse_vol_weights([[0.01, 0.0], [-0.01, 0.0], [0.0, 0.0]], 3)


def test_erc_on_a_diagonal_covariance_is_inverse_vol():
    weights = erc_weights(np.diag([0.04, 0.01, 0.0025]))  # vols 0.2, 0.1, 0.05

    assert weights.tolist() == pytest.approx([1 / 7, 2 / 7, 4 / 7], rel=1e-12)


def test_two_asset_erc_is_inverse_vol_at_any_correlation():
    weights = erc_weights([[0.04, 0.01], [0.01, 0.01]])  # vols 0.2, 0.1, correlation 0.5

    assert weights.tolist() == pytest.approx([1 / 3, 2 / 3], rel=1e-9)


def test_erc_equalises_risk_contributions():
    weights = erc_weights(CORRELATED)
    contributions = weights * (CORRELATED @ weights)

    assert weights.sum() == pytest.approx(1.0)
    assert np.all(weights > 0)
    assert contributions == pytest.approx(np.full(3, contributions.mean()), rel=1e-9)


def test_erc_raises_when_it_cannot_converge():
    with pytest.raises(ValueError, match="did not converge within 1 sweeps"):
        erc_weights(CORRELATED, max_sweeps=1)


@pytest.mark.parametrize(
    "cov",
    [[0.04, 0.01], [[0.04, 0.0], [0.0, 0.0]], [[0.04, 0.01], [0.0, 0.01]]],
)
def test_erc_rejects_a_malformed_covariance(cov):
    with pytest.raises(ValueError, match="symmetric covariance"):
        erc_weights(cov)
