# Backtest methodology

The backtest asks one question: does the deterministic quant core, factors to shortlist to portfolio to risk engine to orders, have an edge after realistic costs? It is repeatable and offline.

## What it does not test

The LLM research layer is out of scope. It cannot be backtested honestly: its models have seen the historical period and its tools fetch live vendor data. In the replay, research is replaced by a neutral stand-in that rates every long a buy and every short a sell with equal conviction, so every name is confirmed and the research layer neither adds nor removes anything. A good result therefore says something about the factors, the portfolio construction and the risk engine, and nothing about the LLM layer.

Also out of scope in v1: settlement, attribution and thesis verification (they report on real research and real fills), same-day liquidation when a breaker trips (a drawdown flatten fills at the next open after the cycle that sees the trip), resuming an interrupted run, paid data for delisted names, and size-based slippage.

## How the replay works

The replay runs the same cycle code as live trading, with simulated parts injected: a frozen data provider, a point-in-time universe, the neutral researcher, an approval gate that always says yes, and a simulated broker. For each trading day in the window:

1. The simulated broker closes out any held name that has stopped trading, applies splits and dividends dated that day, then fills pending orders at the day's open, with slippage.
2. At the close it accrues short borrow cost, marks the book to market and saves an account snapshot. A snapshot is saved every trading day, so the circuit breakers see daily moves.
3. The breakers are evaluated on those snapshots. A daily-loss trip halts planning when the next cycle runs, as in live trading. A drawdown trip latches: the next cycle closes the whole book (sells longs, buys shorts back) with no planning or approval. The book then stays flat for 28 calendar days from the first flat snapshot after the trip, and re-arms with its peak re-based to that day's NAV. Re-basing alone would let repeated trip, flatten and re-arm rounds bleed NAV without bound, so the latch also tracks the all-time high NAV, which is never re-based. A book that ever reaches 20% below that high is terminal, checked at every snapshot whatever the latch status: it trips even while armed (a slow bleed with no single 8% drop), and if it was already latched, a breach during the cooldown counts even when the NAV recovers before the re-arm date. A terminal latch stays latched for the rest of the run (cycles are `flattened-breaker`, then `halted-cooldown`); only a human reset clears it in live trading. In live trading `hedge-fund breaker reset [--at DATE]` (default today) writes an append-only record `<root>/breaker/<date>_<time>.json`; the next cycle replays NAV only from the latest reset date, so the all-time high, the peak and the terminal flag all restart there, and a later breach can trip a new terminal latch. The cycle report marks a halted cycle on a terminal latch (`terminal: true`), and the CLI says so. A backtest never writes a reset, so it is unaffected. The report counts the days the daily-loss breaker would have tripped and the days the drawdown latch was latched.
4. On the first trading day of each calendar month, after the close, a cycle runs with data up to that close. Its orders fill at the next trading day's open, as they would live. A window that starts mid-month first rebalances the following month.

When the window ends, the harness computes the metrics and writes a summary.

The optimizer has no volatility or per-name risk-share constraint, and the risk engine vetoes a whole book that breaches either limit. So that near-misses do not leave the stale book in place, each cycle first runs a scale-down pass on the proposed book, with the risk check's own factor model: a name whose share of total variance is over its limit (less a 2% margin) is shrunk, then the whole book is scaled uniformly to bring its volatility under the limit (less the same margin). The pass only ever shrinks weights and never loosens a limit, and the risk engine still checks the adjusted book and keeps its veto. The scale factor and the clipped names are recorded on each cycle report.

## Costs

- Fills at the next session's open, with 5 basis points of adverse slippage.
- Short borrow at 0.5% a year on the short's market value, accrued at each close over the calendar days since the previous close.
- Zero commission.
- Slippage and the borrow rate are configurable.

## Point-in-time rules

- **Prices** are seen as of the modelled date. Every split dated after that date is undone. Dividends adjust prices only where the ex-date is on or before that date.
- **Fundamentals** count only when filed before the modelled date, and the latest filing for each period and concept wins, so a restatement replaces the original only after its own filing date.
- **Membership** comes from a dated S&P 500 constituents file. A security is identified by ticker and membership span, not by ticker alone. A packaged file flags the spans where a reused ticker belongs to another company, and those spans are excluded and counted.
- **Universe** on each date: the members that day, minus flagged spans. Members that are unpriced or have no sector are then dropped from that cycle's data. Every drop is counted in the report.
- The broker trades on raw, split-unwound prices.
- The window may not start before 2008-01-01, because membership is treated as reliable only from then. The default start is 2012-01-01.

## The data is frozen

A one-off online step builds a content-addressed store: prices from yfinance with split and dividend events, company facts from SEC EDGAR with every filing's row, and sectors (a current static list, with the SEC industry code as a fallback). The store carries a manifest of digests. The replay is offline and refuses to run if the store does not match its manifest.

## Failing closed

The replay counts, reports and continues when a member is unpriced, has no sector or no fundamentals, when a held name stops trading, when a cycle ends blocked or halted, and when the open is missing on a fill day (the order is rejected, never filled at the close). It aborts with a clear message on a digest mismatch, a non-empty output directory, a broker that is not the simulated one, a clock that does not move forward, any exception from the cycle, a failed cycle, a window outside the store's coverage or with fewer than three trading days, a day without a SPY close, or a precomputed shortlist that disagrees with the cycle's own. Its wiring builds only the simulated broker, so it has no route to a real one.

## Residual biases

These remain after the rules above, and every report prints them:

- Sectors are current, not historical.
- yfinance coverage of delisted names is incomplete (see the unpriced count).
- Membership accuracy depends on its source dataset.
- Late removals: dataset dates can trail the effective date, so a removed stock may be held a few extra days (late additions never look ahead).
- Ticker reuse not listed in the flagged-spans file may remain: a reused symbol can return another company's prices, CIK and facts.
- The breakers are checked only at cycle time (monthly rebalances in a backtest): a drawdown flatten can land up to one rebalance period after the actual cross, and the daily-loss breaker sees only the one-day move on the cycle date.

### Membership coverage (survivorship)

Every `backtest run` also writes `coverage/<run-id>.json` beside the report and prints one `Coverage:` line. For each membership span it counts the trading days in the run window on which the member had a stored close, and sums them over all spans. The headline fraction is priced member-days over all member-days, so a long-lived member weighs more than a short-lived one. Days covered by a flagged span are counted separately and left out of both sides. The file also lists every span with its window days, flagged days, priced days, first priced date and coverage, and counts the spans with zero, partial and full coverage.

An unpriced member-day is a day the replay cannot trade that name, so the result rests on the survivors. Names that failed or were acquired are the ones yfinance most often lacks, so a coverage below 100% biases the results upward, and the shortfall is not spread evenly across years. Read the fraction with the Honesty counts below, not instead of them.

The flagged-spans list is frozen into the store, so editing the packaged file changes nothing for an existing store. `hedge-fund backtest reflag --store SRC --out DST` writes a copy of SRC with only its flagged spans replaced by the packaged list, without fetching anything. It prints both digests and the spans added and removed. The copy has a new digest and so new run ids, and the original is untouched; an existing `--out` is refused.

Known gap: IR has a single open-ended membership row that joins the old Ingersoll-Rand (to 2020-03) to today's IR, whose stored prices begin in 2017-05. An exact-span flag cannot yet separate them, so IR is not flagged.

## Honesty counts

Next to the performance metrics (return against SPY, volatility, Sharpe ratio, maximum drawdown, turnover, trading costs and beta), the report gives counts of the unpriced members by reason (one reason is having no sector), members with no fundamentals, distinct flagged tickers excluded from a rebalance-day universe, held names that were closed out because they stopped trading, rejected orders, breaker days (days the daily-loss breaker would trip and days the drawdown latch was latched), drawdown flattens and cooldown cycles, and cycle outcomes such as blocked and halted. They show how much of the universe and how many cycles the result actually rests on.

In the dashboard charts, the SPY benchmark may cover only part of the NAV window. It is then drawn over the dates it covers. The backtest report's benchmark and excess returns are full-window figures. The benchmark is left out when it does not overlap the NAV dates, or when any covered close is not positive and finite.
