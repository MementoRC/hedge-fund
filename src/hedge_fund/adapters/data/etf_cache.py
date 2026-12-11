"""On-disk cache in front of any EtfBarsProvider."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from hedge_fund.adapters.data._atomic import atomic_write
from hedge_fund.adapters.data._clock import market_today
from hedge_fund.ports.etf_prices import EtfBars, EtfBarsProvider

_ONE_DAY = timedelta(days=1)


@dataclass(frozen=True)
class _Cached:
    bars: EtfBars
    tickers: tuple[str, ...]
    start: date
    end: date

    def covers(self, tickers: Sequence[str], start: date, end: date) -> bool:
        return set(tickers) <= set(self.tickers) and self.start <= start and end <= self.end


class CachingEtfBars:
    """Serves bars from cache_dir (opens.parquet, closes.parquet, coverage.json).

    A request the cache does not cover is refetched for the requested tickers over the union of
    the requested and cached ranges and replaces the whole cache: adjusted prices are restated
    after every dividend, so fetches are never spliced. Coverage ends at most yesterday (New
    York), so a bar of today is refetched later. Unreadable cache files, or files that lack a ticker the coverage claims, count as a miss.
    """

    def __init__(
        self, inner: EtfBarsProvider, cache_dir: Path, clock: Callable[[], date] = market_today
    ) -> None:
        self._inner = inner
        self._dir = Path(cache_dir)
        self._clock = clock

    def bars(self, tickers: Sequence[str], start: date, end: date) -> EtfBars:
        requested = list(tickers)
        cached = self._read()
        if cached is not None and cached.covers(requested, start, end):
            try:
                return _slice(cached.bars, requested, start, end)
            except KeyError:  # files and coverage disagree (a crash mid-write): a miss
                cached = None
        if cached is None:
            fetch_start, fetch_end = start, end
        else:
            fetch_start, fetch_end = min(start, cached.start), max(end, cached.end)
        fresh = self._inner.bars(requested, fetch_start, fetch_end)
        self._write(fresh, requested, fetch_start, min(fetch_end, self._clock() - _ONE_DAY))
        return _slice(fresh, requested, start, end)

    def _read(self) -> _Cached | None:
        coverage = self._dir / "coverage.json"
        if not coverage.is_file():
            return None
        try:
            span = json.loads(coverage.read_text(encoding="utf-8"))
            return _Cached(
                bars=EtfBars(
                    pd.read_parquet(self._dir / "opens.parquet"),
                    pd.read_parquet(self._dir / "closes.parquet"),
                ),
                tickers=tuple(span["tickers"]),
                start=date.fromisoformat(span["start"]),
                end=date.fromisoformat(span["end"]),
            )
        except (OSError, ValueError, KeyError, TypeError):
            return None  # a corrupt cache is a miss and is overwritten by the refetch

    def _write(self, bars: EtfBars, tickers: list[str], start: date, end: date) -> None:
        # coverage goes first and returns last: an interrupted refresh leaves files without
        # coverage (a miss), never old coverage beside bars of two generations
        (self._dir / "coverage.json").unlink(missing_ok=True)
        atomic_write(self._dir / "opens.parquet", bars.opens.to_parquet)
        atomic_write(self._dir / "closes.parquet", bars.closes.to_parquet)
        span = json.dumps({"tickers": tickers, "start": start.isoformat(), "end": end.isoformat()})
        atomic_write(
            self._dir / "coverage.json", lambda path: path.write_text(span, encoding="utf-8")
        )


def _slice(bars: EtfBars, tickers: list[str], start: date, end: date) -> EtfBars:
    return EtfBars(_cut(bars.opens, tickers, start, end), _cut(bars.closes, tickers, start, end))


def _cut(frame: pd.DataFrame, tickers: list[str], start: date, end: date) -> pd.DataFrame:
    rows = (frame.index >= pd.Timestamp(start)) & (frame.index <= pd.Timestamp(end))
    return frame.loc[rows, tickers]
