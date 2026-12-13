"""The fixed candidate and baseline list of the static-mix spec (sections 3 and 4)."""

from __future__ import annotations

import numpy as np
import pytest

from hedge_fund.engine.allocation.risk_weights import erc_weights, inverse_vol_weights
from hedge_fund.engine.allocation.rules import (
    BASELINES,
    CANDIDATES,
    G80_SHY20,
    G100,
    NEIGHBOURS,
    TICKERS,
)

NO_HISTORY = np.empty((0, 5))


def test_the_universe_order():
    assert TICKERS == ("SPY", "QQQ", "TLT", "GLD", "SHY")


def test_the_candidates_are_the_six_pre_registered_trials():
    assert [(rule.name, rule.lookback) for rule in CANDIDATES] == [
        ("IV5", 252),
        ("ERC5", 252),
        ("IV5-126", 126),
        ("IV5-504", 504),
        ("ERC5-126", 126),
        ("ERC5-504", 504),
    ]
    assert all(rule.rebalance for rule in CANDIDATES)


def test_each_primary_candidate_has_two_neighbours():
    assert dict(NEIGHBOURS) == {"IV5": ("IV5-126", "IV5-504"), "ERC5": ("ERC5-126", "ERC5-504")}
    named = set(NEIGHBOURS) | {name for pair in NEIGHBOURS.values() for name in pair}
    assert named == {rule.name for rule in CANDIDATES}


def test_baseline_names():
    assert [rule.name for rule in BASELINES] == ["G100", "G80/SHY20", "EW5", "QQQ-BH", "SPY-BH"]
    assert BASELINES[:2] == (G100, G80_SHY20)


@pytest.mark.parametrize(
    ("index", "weights", "rebalance"),
    [
        (0, [0.25, 0.0, 0.25, 0.25, 0.25], True),
        (1, [0.2, 0.0, 0.2, 0.2, 0.4], True),
        (2, [0.2, 0.2, 0.2, 0.2, 0.2], True),
        (3, [0.0, 1.0, 0.0, 0.0, 0.0], False),
        (4, [1.0, 0.0, 0.0, 0.0, 0.0], False),
    ],
)
def test_baseline_weights(index, weights, rebalance):
    rule = BASELINES[index]

    assert rule.weights(NO_HISTORY).tolist() == pytest.approx(weights)
    assert rule.rebalance is rebalance
    assert rule.lookback == 0


def test_risk_rules_use_their_own_trailing_window():
    history = np.random.default_rng(3).normal(0.0, 0.01, size=(600, 5))
    by_name = {rule.name: rule for rule in CANDIDATES}

    assert by_name["IV5-126"].weights(history) == pytest.approx(inverse_vol_weights(history, 126))
    assert by_name["ERC5-504"].weights(history) == pytest.approx(
        erc_weights(np.cov(history[-504:], rowvar=False))
    )
