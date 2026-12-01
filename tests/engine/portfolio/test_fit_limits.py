"""Tests for the pre-check scale-down: vol scaled, name_risk clipped, the veto left as backstop."""

import dataclasses
from datetime import date

import pandas as pd
import pytest

from hedge_fund.domain.portfolio import Position, TargetPortfolio
from hedge_fund.domain.shortlist import Side
from hedge_fund.engine.portfolio.fit_limits import fit_to_risk_limits
from hedge_fund.engine.risk.factor_model import FactorModel, decompose
from hedge_fund.engine.risk.limits import RiskLimits, check_exposures, check_risk

FACTORS = ["market", "Energy", "Tech"]
MODEL = FactorModel(
    exposures=pd.DataFrame(
        [
            [1.0, 0.0, 1.0],
            [0.5, 0.0, 1.0],
            [1.5, 0.0, 1.0],
            [-0.5, 1.0, 0.0],
            [0.5, 1.0, 0.0],
        ],
        index=["A", "B", "C", "E1", "E2"],
        columns=FACTORS,
    ),
    factor_cov=pd.DataFrame(
        [[0.04, 0.0, 0.005], [0.0, 0.01, 0.0], [0.005, 0.0, 0.02]],
        index=FACTORS,
        columns=FACTORS,
    ),
    specific_var={"A": 0.04, "B": 0.09, "C": 0.0625, "E1": 0.01, "E2": 0.0225},
    usable_days=252,
)
SECTOR = {"A": "Tech", "B": "Tech", "C": "Tech", "E1": "Energy", "E2": "Energy"}
WEIGHTS = {"A": 0.1, "B": -0.05, "C": 0.03, "E1": -0.08, "E2": 0.06}
MARGIN = 0.02
LOOSE = RiskLimits(
    gross=10.0,
    max_weight=1.0,
    beta_band=10.0,
    sector_net=10.0,
    sector_gross=10.0,
    net=10.0,
    vol=10.0,
    name_risk=10.0,
    factor_share=1.0,
)


def _book(
    weights: dict[str, float] = WEIGHTS, betas: dict[str, float] | None = None
) -> TargetPortfolio:
    betas = betas or {}
    positions = tuple(
        Position(
            ticker=t,
            sector=SECTOR[t],
            side=Side.LONG if w > 0 else Side.SHORT,
            weight=w,
            alpha=0.0,
            beta=betas.get(t, 0.0),
        )
        for t, w in weights.items()
    )
    return TargetPortfolio(
        as_of=date(2026, 9, 30),
        positions=positions,
        excluded={},
        gross=sum(abs(w) for w in weights.values()),
        net=sum(weights.values()),
        beta=sum(betas.get(t, 0.0) * w for t, w in weights.items()),
        expected_vol=0.05,
    )


def _weights(book: TargetPortfolio) -> dict[str, float]:
    return {p.ticker: p.weight for p in book.positions}


def test_vol_above_the_limit_is_scaled_to_the_margin() -> None:
    base = decompose(MODEL, WEIGHTS).total_vol
    limits = dataclasses.replace(LOOSE, vol=base * 0.8)
    fitted, fit = fit_to_risk_limits(_book(), MODEL, limits=limits, margin=MARGIN)
    vol = decompose(MODEL, _weights(fitted)).total_vol
    assert vol == pytest.approx(limits.vol * (1 - MARGIN))
    assert fit.scale == pytest.approx(limits.vol * (1 - MARGIN) / base)
    assert fit.clipped == ()
    assert fit.fits is True
    for ticker, weight in _weights(fitted).items():
        assert weight == pytest.approx(WEIGHTS[ticker] * fit.scale)
    assert fitted.gross == pytest.approx(_book().gross * fit.scale)
    assert fitted.net == pytest.approx(_book().net * fit.scale)


def test_a_name_over_name_risk_is_clipped_below_it() -> None:
    shares = decompose(MODEL, WEIGHTS).by_name
    worst = max(shares, key=lambda t: shares[t])
    limits = dataclasses.replace(LOOSE, name_risk=shares[worst] * 0.8)
    fitted, fit = fit_to_risk_limits(_book(), MODEL, limits=limits, margin=MARGIN)
    after = decompose(MODEL, _weights(fitted)).by_name
    assert worst in fit.clipped
    assert all(share <= limits.name_risk * (1 - MARGIN) for share in after.values())
    assert abs(_weights(fitted)[worst]) < abs(WEIGHTS[worst])
    assert fit.fits is True


def test_a_book_within_limits_is_returned_unchanged() -> None:
    book = _book()
    fitted, fit = fit_to_risk_limits(book, MODEL, limits=LOOSE, margin=MARGIN)
    assert fitted is book
    assert (fit.scale, fit.clipped, fit.fits) == (1.0, (), True)


def test_an_empty_book_is_returned_unchanged() -> None:
    book = _book({})
    fitted, fit = fit_to_risk_limits(book, MODEL, limits=LOOSE, margin=MARGIN)
    assert fitted is book
    assert fit.scale == 1.0


def test_an_unassessable_name_leaves_the_book_to_the_veto() -> None:
    book = _book()
    stranger = dataclasses.replace(book.positions[0], ticker="Q")
    book = dataclasses.replace(book, positions=(*book.positions, stranger))
    limits = dataclasses.replace(LOOSE, vol=0.001)
    fitted, fit = fit_to_risk_limits(book, MODEL, limits=limits, margin=MARGIN)
    assert fitted is book
    assert fit.fits is False


def test_clipping_that_breaks_another_limit_falls_through_to_the_veto() -> None:
    shares = decompose(MODEL, WEIGHTS).by_name
    worst = max(shares, key=lambda t: shares[t])
    other = next(t for t in WEIGHTS if t != worst)
    # beta exposure cancels exactly on the proposed book, so clipping ``worst`` unbalances it
    betas = {worst: 1.0, other: -WEIGHTS[worst] / WEIGHTS[other]}
    book = _book(betas=betas)
    limits = dataclasses.replace(LOOSE, beta_band=1e-3, name_risk=shares[worst] * 0.8)
    assert check_exposures(book, limits=limits) == []
    fitted, fit = fit_to_risk_limits(book, MODEL, limits=limits, margin=MARGIN)
    assert fit.fits is False
    assert fitted is not book
    assert [v.check for v in check_exposures(fitted, limits=limits)] == ["beta"]


@pytest.mark.parametrize("vol_frac", [0.5, 0.9, 1.5])
@pytest.mark.parametrize("name_frac", [0.4, 0.8, 1.5])
def test_the_risk_check_approves_vol_and_name_risk_after_the_pass(
    vol_frac: float, name_frac: float
) -> None:
    breakdown = decompose(MODEL, WEIGHTS)
    limits = dataclasses.replace(
        LOOSE,
        vol=breakdown.total_vol * vol_frac,
        name_risk=max(breakdown.by_name.values()) * name_frac,
    )
    fitted, fit = fit_to_risk_limits(_book(), MODEL, limits=limits, margin=MARGIN)
    violations = check_risk(decompose(MODEL, _weights(fitted)), limits=limits)
    assert [v.check for v in violations] == []
    assert fit.fits is True


def test_positions_stay_in_canonical_order_and_side() -> None:
    breakdown = decompose(MODEL, WEIGHTS)
    limits = dataclasses.replace(LOOSE, name_risk=max(breakdown.by_name.values()) * 0.3)
    fitted, _ = fit_to_risk_limits(_book(), MODEL, limits=limits, margin=MARGIN)
    weights = _weights(fitted)
    longs = sorted((t for t, w in weights.items() if w > 0), key=lambda t: (-weights[t], t))
    shorts = sorted((t for t, w in weights.items() if w < 0), key=lambda t: (weights[t], t))
    assert [p.ticker for p in fitted.positions] == longs + shorts
    assert all((p.weight > 0) == (p.side is Side.LONG) for p in fitted.positions)


@pytest.mark.parametrize("margin", [-0.01, 1.0, float("nan")])
def test_an_invalid_margin_raises(margin: float) -> None:
    with pytest.raises(ValueError, match="margin"):
        fit_to_risk_limits(_book(), MODEL, limits=LOOSE, margin=margin)
