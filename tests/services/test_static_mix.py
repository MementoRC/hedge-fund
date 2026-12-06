"""The static-mix runner end to end on synthetic bars (offline)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np
import pytest

from hedge_fund.engine.allocation.backtest import first_signal_day, price_nav, simulate
from hedge_fund.engine.allocation.mix_metrics import excess_returns
from hedge_fund.engine.allocation.periods import HoldoutSealedError, Period, nav_window
from hedge_fund.engine.allocation.rules import BASELINES, CANDIDATES, TICKERS
from hedge_fund.engine.backtest.deflated_sharpe import return_moments
from hedge_fund.ports.etf_prices import EtfBars
from hedge_fund.services import static_mix
from hedge_fund.services.static_mix import StaticMixReport, run_static_mix
from tests.etf_bars import FakeEtfBars, synthetic_bars

DATA = synthetic_bars(date(2005, 1, 3), date(2024, 6, 28))
LATEST = date(2024, 6, 28)
VALIDATION_START, VALIDATION_END = date(2019, 1, 1), date(2022, 12, 31)


class LeakyBars(FakeEtfBars):
    """A provider that ignores ``end`` and returns everything it has."""

    def bars(self, tickers: Sequence[str], start: date, end: date) -> EtfBars:
        self.calls.append((tuple(tickers), start, end))
        return self.data


@pytest.fixture(scope="module")
def research() -> tuple[FakeEtfBars, StaticMixReport]:
    fake = FakeEtfBars(DATA)
    return fake, run_static_mix(fake, Period.RESEARCH, latest=LATEST)


def test_research_fetches_nothing_after_2018(research):
    fake, _ = research

    assert fake.calls == [(TICKERS, date(2005, 1, 1), date(2018, 12, 31))]


def test_research_starts_at_the_first_common_rebalance(research):
    _, report = research
    index = DATA.closes.index[DATA.closes.index <= "2018-12-31"]

    assert report.start == first_signal_day(index, 504)
    assert report.end == date(2018, 12, 31)


def test_research_reports_every_rule_and_the_two_primary_verdicts(research):
    _, report = research

    assert set(report.metrics) == {rule.name for rule in (*CANDIDATES, *BASELINES)}
    assert set(report.turnover) == set(report.metrics)
    assert set(report.comparisons) == {f"{rule.name} vs G100" for rule in CANDIDATES}
    assert report.deflated_sharpe == {}
    assert report.core is None  # research decides nothing
    assert [(v.candidate, v.period) for v in report.verdicts] == [
        ("IV5", Period.RESEARCH),
        ("ERC5", Period.RESEARCH),
    ]
    assert [c.name for c in report.verdicts[0].checks] == [
        "cagr_margin",
        "sharpe_margin",
        "calmar",
        "neighbourhood",
    ]


def test_buy_and_hold_turns_over_once(research):
    _, report = research
    years = (report.end - report.start).days / 365.25

    assert report.turnover["SPY-BH"] == pytest.approx(1 / years)


def test_validation_adds_g80_comparisons_and_the_deflated_sharpe():
    fake = FakeEtfBars(DATA)

    report = run_static_mix(fake, Period.VALIDATION, latest=LATEST)

    assert fake.calls == [(TICKERS, date(2005, 1, 1), date(2022, 12, 31))]
    assert report.start == date(2018, 12, 31)  # the base close before the period
    assert report.end == date(2022, 12, 30)
    assert {"IV5 vs G80/SHY20", "ERC5 vs G80/SHY20"} <= set(report.comparisons)
    assert set(report.deflated_sharpe) == {"IV5", "ERC5"}
    assert all(0.0 <= value <= 1.0 for value in report.deflated_sharpe.values())
    assert [c.name for c in report.verdicts[0].checks][-2:] == [
        "deflated_sharpe",
        "beats_g80_shy20",
    ]
    passers = tuple(v.candidate for v in report.verdicts if v.passed)
    assert report.core == (passers or ("G100",))


def test_validation_deflates_against_the_six_trials_over_the_validation_window(monkeypatch):
    captured = []

    def spy(returns, trial_sharpes):
        captured.append((len(returns), list(trial_sharpes), np.asarray(returns)))
        return 0.5

    monkeypatch.setattr(static_mix, "deflated_sharpe", spy)

    run_static_mix(FakeEtfBars(DATA), Period.VALIDATION, latest=LATEST)

    closes = DATA.closes.loc[: str(VALIDATION_END)]
    opens = DATA.opens.loc[: str(VALIDATION_END)]
    start = first_signal_day(closes.index, 504)
    rf = nav_window(price_nav(closes["SHY"], start), VALIDATION_START, VALIDATION_END)
    expected = [
        return_moments(
            excess_returns(
                nav_window(
                    simulate(opens, closes, rule, start=start).nav,
                    VALIDATION_START,
                    VALIDATION_END,
                ),
                rf,
            )
        )[0]
        for rule in CANDIDATES
    ]
    validation_days = len(closes.loc[str(VALIDATION_START) :])
    assert [count for count, _, _ in captured] == [validation_days, validation_days]  # no pre-2019
    for _, trials, _ in captured:
        assert len(trials) == 6
        assert trials == pytest.approx(expected)

    # An independent computation: simple returns by hand, no production helpers.
    def simple(navs: list[float]) -> np.ndarray:
        values = np.asarray(navs, dtype=float)
        return values[1:] / values[:-1] - 1

    rf_navs = [point.nav for point in rf]
    by_hand = []
    for rule in CANDIDATES:
        nav = nav_window(
            simulate(opens, closes, rule, start=start).nav, VALIDATION_START, VALIDATION_END
        )
        by_hand.append(simple([point.nav for point in nav]) - simple(rf_navs))
    assert [rule.name for rule in CANDIDATES[:2]] == ["IV5", "ERC5"]  # the two that are tested
    for (_, _, returns), series in zip(captured, by_hand, strict=False):
        assert returns == pytest.approx(series)
    # return_moments' Sharpe is per-period (not annualised): mean / std(ddof=1).
    trials = captured[0][1]
    for series in by_hand:
        sharpe = float(np.mean(series) / np.std(series, ddof=1))
        assert any(trial == pytest.approx(sharpe) for trial in trials)


@pytest.mark.parametrize("unseal_holdout", [False, True])
def test_a_research_run_rejects_bars_past_its_end_whatever_the_flag(unseal_holdout):
    with pytest.raises(HoldoutSealedError, match="past 2018-12-31"):
        run_static_mix(
            LeakyBars(DATA), Period.RESEARCH, latest=LATEST, unseal_holdout=unseal_holdout
        )


def test_validation_cannot_see_anything_dated_2023_or_later():
    pre_2023 = EtfBars(DATA.opens.loc[:"2022-12-31"], DATA.closes.loc[:"2022-12-31"])
    full, cut = FakeEtfBars(DATA), FakeEtfBars(pre_2023)

    report = run_static_mix(full, Period.VALIDATION, latest=LATEST)

    assert report == run_static_mix(cut, Period.VALIDATION, latest=LATEST)
    assert [call[2] for call in full.calls + cut.calls] == [VALIDATION_END] * 2


@pytest.mark.parametrize("unseal_holdout", [False, True])
def test_a_validation_run_rejects_bars_from_2023_on_whatever_the_flag(unseal_holdout):
    with pytest.raises(HoldoutSealedError, match="past 2022-12-31"):
        run_static_mix(
            LeakyBars(DATA), Period.VALIDATION, latest=LATEST, unseal_holdout=unseal_holdout
        )


def test_leaked_opens_alone_are_rejected():
    closes_to_2018 = DATA.closes.loc[:"2018-12-31"]
    leaky = LeakyBars(EtfBars(DATA.opens, closes_to_2018))

    with pytest.raises(HoldoutSealedError, match="past 2018-12-31"):
        run_static_mix(leaky, Period.RESEARCH, latest=LATEST)


def test_the_holdout_is_sealed_and_fetches_nothing():
    fake = FakeEtfBars(DATA)

    with pytest.raises(HoldoutSealedError):
        run_static_mix(fake, Period.HOLDOUT, latest=LATEST)
    assert fake.calls == []


def test_the_holdout_rejects_a_latest_before_its_start():
    fake = FakeEtfBars(DATA)

    with pytest.raises(ValueError, match="before the holdout start 2023-01-01"):
        run_static_mix(fake, Period.HOLDOUT, latest=date(2022, 12, 31), unseal_holdout=True)
    assert fake.calls == []


def test_the_unsealed_holdout_runs_to_the_latest_day():
    fake = FakeEtfBars(DATA)

    report = run_static_mix(fake, Period.HOLDOUT, latest=LATEST, unseal_holdout=True)

    assert fake.calls == [(TICKERS, date(2005, 1, 1), LATEST)]
    assert report.start == date(2022, 12, 30)
    assert report.end == LATEST
    assert [c.name for c in report.verdicts[0].checks] == ["matched_cagr", "max_drawdown"]
    assert report.core is not None
