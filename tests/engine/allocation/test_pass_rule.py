"""The pre-registered pass rule (spec section 7) on hand-made comparisons."""

from __future__ import annotations

import pytest

from hedge_fund.engine.allocation.matching import Comparison, Side
from hedge_fund.engine.allocation.mix_metrics import MixMetrics
from hedge_fund.engine.allocation.pass_rule import (
    Check,
    Verdict,
    core_decision,
    holdout_verdict,
    margin_checks,
    research_verdict,
    validation_verdict,
)
from hedge_fund.engine.allocation.periods import Period


def _metrics(cagr=0.06, sharpe=0.9, calmar=0.5, drawdown=0.12) -> MixMetrics:
    return MixMetrics(cagr=cagr, sharpe=sharpe, sortino=1.0, max_drawdown=drawdown, calmar=calmar)


BASE = _metrics()
WINNER = _metrics(cagr=0.07, sharpe=1.0, calmar=0.6)
MARGINS_PASS = (Check("cagr_margin", True), Check("sharpe_margin", True), Check("calmar", True))


def _cmp(
    candidate,
    baseline=BASE,
    *,
    blended=Side.CANDIDATE,
    matched=True,
    matched_candidate=None,
    matched_baseline=None,
) -> Comparison:
    if not matched:
        return Comparison(candidate, baseline, blended, None, None, None)
    return Comparison(
        candidate,
        baseline,
        blended,
        0.1,
        candidate if matched_candidate is None else matched_candidate,
        baseline if matched_baseline is None else matched_baseline,
    )


def _checks(verdict: Verdict) -> dict[str, bool]:
    return {check.name: check.passed for check in verdict.checks}


def test_a_clear_winner_passes_all_three_margins():
    assert margin_checks(_cmp(WINNER)) == MARGINS_PASS


@pytest.mark.parametrize(
    ("candidate", "failed"),
    [
        (_metrics(cagr=0.064, sharpe=1.0, calmar=0.6), "cagr_margin"),
        (_metrics(cagr=0.07, sharpe=0.94, calmar=0.6), "sharpe_margin"),
        (_metrics(cagr=0.07, sharpe=1.0, calmar=0.49), "calmar"),
    ],
)
def test_each_margin_fails_on_its_own(candidate, failed):
    checks = margin_checks(_cmp(candidate))

    assert [check.name for check in checks if not check.passed] == [failed]


def test_margins_are_inclusive_at_the_boundary():
    # 0.06 + 0.005 and 0.9 + 0.05 are not exact in floating point; the slack makes them pass
    at_margin = _metrics(cagr=0.065, sharpe=0.95, calmar=0.5)

    assert margin_checks(_cmp(at_margin)) == MARGINS_PASS


def test_a_dsr_of_exactly_the_threshold_passes():
    verdict = validation_verdict("ERC5", _cmp(WINNER), _cmp(WINNER), 0.95)

    assert _checks(verdict)["deflated_sharpe"] is True


def test_no_drawdown_ranks_above_any_calmar():
    assert margin_checks(_cmp(_metrics(cagr=0.07, sharpe=1.0, calmar=None)))[2].passed
    assert not margin_checks(_cmp(WINNER, _metrics(calmar=None)))[2].passed


@pytest.mark.parametrize(("blended", "passed"), [(Side.CANDIDATE, False), (Side.BASELINE, True)])
def test_an_unmatchable_pair_fails_its_higher_drawdown_side(blended, passed):
    checks = margin_checks(_cmp(BASE, blended=blended, matched=False))

    assert [check.passed for check in checks] == [passed] * 3


def test_research_passes_with_one_passing_neighbour():
    verdict = research_verdict("IV5", _cmp(WINNER), [_cmp(BASE), _cmp(WINNER)])

    assert verdict == Verdict(
        "IV5", Period.RESEARCH, True, (*MARGINS_PASS, Check("neighbourhood", True))
    )


def test_margins_use_the_matched_metrics_not_the_raw_ones():
    raw_fails = _cmp(BASE, matched_candidate=WINNER)

    assert margin_checks(raw_fails) == MARGINS_PASS
    assert research_verdict("IV5", raw_fails, [_cmp(WINNER), _cmp(BASE)]).passed


def test_margins_fail_when_only_the_raw_metrics_pass():
    matched_fails = _cmp(WINNER, matched_candidate=BASE)

    failed = [check.name for check in margin_checks(matched_fails) if not check.passed]
    assert failed == ["cagr_margin", "sharpe_margin"]
    assert not research_verdict("IV5", matched_fails, [_cmp(WINNER), _cmp(WINNER)]).passed


RAW_G100 = _metrics(cagr=0.08, sharpe=1.0, calmar=0.6)


def test_margins_use_the_matched_baseline_when_the_baseline_was_blended():
    blended_g100 = _cmp(WINNER, RAW_G100, blended=Side.BASELINE, matched_baseline=BASE)

    assert margin_checks(blended_g100) == MARGINS_PASS


def test_holdout_cagr_uses_the_matched_baseline_when_the_baseline_was_blended():
    blended_g100 = _cmp(
        _metrics(cagr=0.07, drawdown=0.10),
        RAW_G100,
        blended=Side.BASELINE,
        matched_baseline=BASE,
    )

    assert _checks(holdout_verdict("IV5", blended_g100))["matched_cagr"] is True


@pytest.mark.parametrize("count", [0, 1, 3])
def test_research_needs_exactly_two_neighbours(count):
    with pytest.raises(ValueError, match="exactly 2 neighbours"):
        research_verdict("IV5", _cmp(WINNER), [_cmp(WINNER)] * count)


def test_research_fails_without_a_passing_neighbour():
    verdict = research_verdict("IV5", _cmp(WINNER), [_cmp(BASE), _cmp(BASE)])

    assert not verdict.passed
    assert _checks(verdict)["neighbourhood"] is False


def test_validation_adds_the_deflated_sharpe_and_beating_g80():
    verdict = validation_verdict("ERC5", _cmp(WINNER), _cmp(WINNER), 0.96)

    assert verdict.passed
    assert verdict.period is Period.VALIDATION
    assert list(_checks(verdict)) == [
        "cagr_margin",
        "sharpe_margin",
        "calmar",
        "deflated_sharpe",
        "beats_g80_shy20",
    ]


def test_validation_fails_below_the_dsr_threshold():
    verdict = validation_verdict("ERC5", _cmp(WINNER), _cmp(WINNER), 0.94)

    assert not verdict.passed
    assert _checks(verdict)["deflated_sharpe"] is False


def test_validation_needs_strictly_more_cagr_than_g80():
    verdict = validation_verdict("ERC5", _cmp(WINNER), _cmp(BASE), 0.99)

    assert _checks(verdict)["beats_g80_shy20"] is False


@pytest.mark.parametrize(("blended", "beats"), [(Side.CANDIDATE, False), (Side.BASELINE, True)])
def test_an_unmatchable_g80_pair_fails_its_higher_drawdown_side(blended, beats):
    vs_g80 = _cmp(BASE, blended=blended, matched=False)

    verdict = validation_verdict("ERC5", _cmp(WINNER), vs_g80, 0.99)

    assert _checks(verdict)["beats_g80_shy20"] is beats


def test_holdout_passes_on_matched_cagr_and_raw_drawdown():
    verdict = holdout_verdict("IV5", _cmp(_metrics(drawdown=0.10)))

    assert verdict.passed
    assert verdict.period is Period.HOLDOUT
    assert _checks(verdict) == {"matched_cagr": True, "max_drawdown": True}


def test_holdout_fails_on_a_deeper_drawdown():
    verdict = holdout_verdict("IV5", _cmp(_metrics(drawdown=0.13)))

    assert _checks(verdict) == {"matched_cagr": True, "max_drawdown": False}


def test_holdout_drawdown_is_the_raw_one_not_the_matched_one():
    raw_deeper = _cmp(
        _metrics(drawdown=0.13), matched_candidate=_metrics(drawdown=0.12), matched_baseline=BASE
    )

    assert _checks(holdout_verdict("IV5", raw_deeper))["max_drawdown"] is False


def test_holdout_drawdown_equal_to_g100s_passes():
    verdict = holdout_verdict("IV5", _cmp(_metrics(drawdown=BASE.max_drawdown)))

    assert _checks(verdict)["max_drawdown"] is True


@pytest.mark.parametrize(("blended", "cagr"), [(Side.CANDIDATE, False), (Side.BASELINE, True)])
def test_an_unmatchable_holdout_pair_fails_its_higher_drawdown_side(blended, cagr):
    vs_g100 = _cmp(_metrics(drawdown=0.10), blended=blended, matched=False)

    assert _checks(holdout_verdict("IV5", vs_g100))["matched_cagr"] is cagr


def _verdict(candidate: str, passed: bool) -> Verdict:
    return Verdict(candidate, Period.VALIDATION, passed, ())


def test_the_core_stays_g100_when_nothing_passes():
    assert core_decision([_verdict("IV5", False), _verdict("ERC5", False)]) == ("G100",)


def test_the_core_is_the_single_passer():
    assert core_decision([_verdict("IV5", False), _verdict("ERC5", True)]) == ("ERC5",)


def test_every_passer_is_returned_for_the_owner_to_choose():
    assert core_decision([_verdict("IV5", True), _verdict("ERC5", True)]) == ("IV5", "ERC5")
