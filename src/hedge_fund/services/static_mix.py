"""Research runner for the static risk-weighted ETF mix (spec 2026-12-04).

Fetches the bars through the port, runs every pre-registered candidate and baseline with the
same mechanics from the first common rebalance, and evaluates the pass rule for one period.
Nothing after the period's end is fetched, and the holdout raises HoldoutSealedError before
any fetch unless ``unseal_holdout`` is passed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from hedge_fund.domain.risk import NavHistory
from hedge_fund.engine.allocation.backtest import (
    annual_turnover,
    first_signal_day,
    price_nav,
    simulate,
)
from hedge_fund.engine.allocation.matching import Comparison, compare
from hedge_fund.engine.allocation.mix_metrics import MixMetrics, excess_returns, mix_metrics
from hedge_fund.engine.allocation.pass_rule import (
    Verdict,
    core_decision,
    holdout_verdict,
    research_verdict,
    validation_verdict,
)
from hedge_fund.engine.allocation.periods import (
    DATA_START,
    HoldoutSealedError,
    Period,
    nav_window,
    visible,
    window,
)
from hedge_fund.engine.allocation.rules import (
    BASELINES,
    CANDIDATES,
    G80_SHY20,
    G100,
    NEIGHBOURS,
    TICKERS,
)
from hedge_fund.engine.backtest.deflated_sharpe import deflated_sharpe, return_moments
from hedge_fund.ports.etf_prices import EtfBarsProvider

RISK_FREE = "SHY"


@dataclass(frozen=True)
class StaticMixReport:
    """One period's results over ``start``..``end`` (``start`` is the base close).

    Raw metrics and annual turnover of every rule; matched comparisons keyed
    ``"<candidate> vs <baseline>"``; the deflated Sharpe of IV5 and ERC5 (validation only);
    their verdicts; and ``core``, the passing candidates or ("G100",) when none pass
    (validation and holdout only; None for research, which decides nothing).
    """

    period: Period
    start: date
    end: date
    metrics: dict[str, MixMetrics]
    turnover: dict[str, float]
    comparisons: dict[str, Comparison]
    deflated_sharpe: dict[str, float]
    verdicts: tuple[Verdict, ...]
    core: tuple[str, ...] | None


def run_static_mix(
    bars: EtfBarsProvider, period: Period, *, latest: date, unseal_holdout: bool = False
) -> StaticMixReport:
    """Run ``period``; ``latest`` ends the holdout.

    HoldoutSealedError before any fetch for a sealed holdout, and after the fetch when a
    research or validation run (whatever ``unseal_holdout`` says) got opens or closes past the
    period's end.
    """
    span = window(period, unseal_holdout=unseal_holdout)
    end = latest if span.end is None else span.end
    if end < span.start:
        raise ValueError(f"latest {latest} is before the holdout start {span.start}")
    fetched = bars.bars(TICKERS, DATA_START, end)
    if period is not Period.HOLDOUT and any(
        bool((frame.index > pd.Timestamp(end)).any()) for frame in (fetched.opens, fetched.closes)
    ):
        raise HoldoutSealedError(f"the provider returned bars past {end} for a {period} run")
    opens = visible(fetched.opens, period, latest=latest, unseal_holdout=unseal_holdout)
    closes = visible(fetched.closes, period, latest=latest, unseal_holdout=unseal_holdout)
    rules = (*CANDIDATES, *BASELINES)
    start = first_signal_day(closes.index, max(rule.lookback for rule in rules))
    first = max(span.start, start)
    runs = {rule.name: simulate(opens, closes, rule, start=start) for rule in rules}
    navs = {name: nav_window(run.nav, first, end) for name, run in runs.items()}
    rf = nav_window(price_nav(closes[RISK_FREE], start), first, end)
    comparisons = {
        _key(rule.name, G100.name): compare(navs[rule.name], navs[G100.name], rf)
        for rule in CANDIDATES
    }
    dsr: dict[str, float] = {}
    if period is Period.VALIDATION:
        for name in NEIGHBOURS:
            comparisons[_key(name, G80_SHY20.name)] = compare(navs[name], navs[G80_SHY20.name], rf)
        dsr = _deflated(navs, rf)
    verdicts = tuple(_verdict(period, name, comparisons, dsr) for name in NEIGHBOURS)
    return StaticMixReport(
        period=period,
        start=rf[0].date,
        end=rf[-1].date,
        metrics={name: mix_metrics(nav, rf) for name, nav in navs.items()},
        turnover={
            name: annual_turnover(run.trades, rf[0].date, rf[-1].date) for name, run in runs.items()
        },
        comparisons=comparisons,
        deflated_sharpe=dsr,
        verdicts=verdicts,
        core=None if period is Period.RESEARCH else core_decision(verdicts),
    )


def _deflated(navs: dict[str, NavHistory], rf: NavHistory) -> dict[str, float]:
    """DSR of each primary candidate against all six trials' daily excess Sharpes."""
    excess = {rule.name: excess_returns(navs[rule.name], rf) for rule in CANDIDATES}
    trials = [return_moments(returns)[0] for returns in excess.values()]
    return {name: deflated_sharpe(excess[name], trials) for name in NEIGHBOURS}


def _verdict(
    period: Period, name: str, comparisons: dict[str, Comparison], dsr: dict[str, float]
) -> Verdict:
    vs_g100 = comparisons[_key(name, G100.name)]
    if period is Period.RESEARCH:
        neighbours = [comparisons[_key(other, G100.name)] for other in NEIGHBOURS[name]]
        return research_verdict(name, vs_g100, neighbours)
    if period is Period.VALIDATION:
        vs_g80 = comparisons[_key(name, G80_SHY20.name)]
        return validation_verdict(name, vs_g100, vs_g80, dsr[name])
    return holdout_verdict(name, vs_g100)


def _key(candidate: str, baseline: str) -> str:
    return f"{candidate} vs {baseline}"
