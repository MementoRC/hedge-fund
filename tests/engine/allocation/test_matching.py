"""Equal-drawdown matching (spec section 6) on hand-sized curves."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from hedge_fund.domain.risk import NavPoint
from hedge_fund.engine.allocation.matching import DrawdownMatch, Side, compare, match_drawdown
from hedge_fund.engine.allocation.mix_metrics import mix_metrics

D0 = date(2024, 1, 1)


def _curve(*values: float) -> tuple[NavPoint, ...]:
    return tuple(NavPoint(date=D0 + timedelta(days=i), nav=v) for i, v in enumerate(values))


FLAT = _curve(1.0, 1.0, 1.0)
HIGH = _curve(1.0, 0.8, 0.88)  # max DD 0.2, then +10%
LOW = _curve(1.0, 0.895, 0.95)  # max DD 0.105


def test_the_smallest_grid_share_that_matches_the_lower_drawdown():
    # blended DD is 0.2 * (1 - s): s = 0.47 gives 0.106 > 0.105, s = 0.48 gives 0.104
    match = match_drawdown(HIGH, LOW, FLAT)

    assert match.s == pytest.approx(0.48)
    assert match.nav is not None
    first = 1 - 0.52 * 0.2
    assert [p.nav for p in match.nav] == pytest.approx([1.0, first, first * (1 + 0.52 * 0.1)])
    assert [p.date for p in match.nav] == [p.date for p in HIGH]


def test_a_curve_already_within_the_drawdown_needs_no_shy():
    assert match_drawdown(LOW, HIGH, FLAT) == DrawdownMatch(0.0, LOW)


def test_not_matchable_when_even_all_shy_draws_down_more():
    shy = _curve(1.0, 0.95, 0.96)

    assert match_drawdown(HIGH, _curve(1.0, 0.99, 1.0), shy) == DrawdownMatch(None, None)


def test_the_step_must_divide_one():
    with pytest.raises(ValueError, match="step must divide 1"):
        match_drawdown(HIGH, LOW, FLAT, step=0.3)


def test_shy_must_share_the_dates():
    shifted = tuple(NavPoint(p.date + timedelta(days=1), p.nav) for p in FLAT)

    with pytest.raises(ValueError, match="same dates"):
        match_drawdown(HIGH, LOW, shifted)


def test_a_riskier_candidate_is_the_blended_side():
    result = compare(HIGH, LOW, FLAT)
    match = match_drawdown(HIGH, LOW, FLAT)

    assert match.nav is not None
    assert result.blended is Side.CANDIDATE
    assert result.s == pytest.approx(0.48)
    assert result.candidate == mix_metrics(HIGH, FLAT)
    assert result.matched_candidate == mix_metrics(match.nav, FLAT)
    assert result.matched_baseline == result.baseline == mix_metrics(LOW, FLAT)


def test_a_riskier_baseline_is_the_blended_side():
    result = compare(LOW, HIGH, FLAT)
    match = match_drawdown(HIGH, LOW, FLAT)

    assert match.nav is not None
    assert result.blended is Side.BASELINE
    assert result.matched_candidate == result.candidate == mix_metrics(LOW, FLAT)
    assert result.matched_baseline == mix_metrics(match.nav, FLAT)


def test_an_unmatchable_pair_has_no_matched_metrics():
    shy = _curve(1.0, 0.95, 0.96)

    result = compare(HIGH, _curve(1.0, 0.99, 1.0), shy)

    assert result.blended is Side.CANDIDATE
    assert result.s is None
    assert result.matched_candidate is None
    assert result.matched_baseline is None
