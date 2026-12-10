"""Price loading with per-ticker caching and schema validation on read.

All network access lives in :func:`_download` and nowhere else, so everything
downstream can be tested offline against synthetic bars.

Two habits are enforced here rather than left to discipline. Cached files are
validated every time they are read, not only when written, because a cache
that silently returns a truncated or misordered series is worse than no cache.
And a ticker that fails is recorded as a failure rather than skipped, because
a universe that quietly shrinks from 86 to 61 names changes what a
cross-sectional result means.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "OHLCV_COLUMNS",
    "FetchReport",
    "PriceDataError",
    "cache_path",
    "validate_bars",
    "read_cached",
    "load_prices",
    "fetch_universe",
    "load_panel",
]

OHLCV_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")

DEFAULT_CACHE = Path("data/raw/prices")


class PriceDataError(ValueError):
    """Raised when a price series fails validation."""


@dataclass
class FetchReport:
    """What a universe fetch actually achieved.

    ``failed`` is deliberately prominent. A silent partial fetch turns a
    cross-sectional study into a study of whichever names happened to
    download, which is not the same thing.
    """

    fetched: dict[str, int] = field(default_factory=dict)
    cached: dict[str, int] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.failed

    @property
    def n_available(self) -> int:
        return len(self.fetched) + len(self.cached)

    def summary(self) -> str:
        lines = [
            f"{self.n_available} tickers available "
            f"({len(self.fetched)} downloaded, {len(self.cached)} from cache)"
        ]
        if self.failed:
            lines.append(f"{len(self.failed)} FAILED:")
            lines.extend(f"  {t}: {why}" for t, why in sorted(self.failed.items()))
        rows = list(self.fetched.values()) + list(self.cached.values())
        if rows:
            lines.append(f"rows per ticker: min {min(rows)}, max {max(rows)}")
        return "\n".join(lines)


def cache_path(ticker: str, cache_dir: Path | str = DEFAULT_CACHE) -> Path:
    return Path(cache_dir) / f"{ticker.upper()}.csv"


def validate_bars(bars: pd.DataFrame, ticker: str = "?", min_rows: int = 60) -> None:
    """Raise :class:`PriceDataError` if the series is not usable.

    Checked here rather than at the point of use, because by then a bad
    series has already become a number in a table.
    """
    missing = [c for c in OHLCV_COLUMNS if c not in bars.columns]
    if missing:
        raise PriceDataError(f"{ticker}: missing columns {missing}")
    if len(bars) < min_rows:
        raise PriceDataError(f"{ticker}: only {len(bars)} rows, need {min_rows}")
    if not isinstance(bars.index, pd.DatetimeIndex):
        raise PriceDataError(f"{ticker}: index is {type(bars.index).__name__}, not dates")
    if not bars.index.is_monotonic_increasing:
        raise PriceDataError(f"{ticker}: dates are not in ascending order")
    if bars.index.has_duplicates:
        dupes = bars.index[bars.index.duplicated()][:3].tolist()
        raise PriceDataError(f"{ticker}: duplicate dates, e.g. {dupes}")

    prices = bars[["open", "high", "low", "close"]]
    if not np.isfinite(prices.to_numpy(dtype=float)).all():
        raise PriceDataError(f"{ticker}: non-finite values in OHLC")
    if (prices.to_numpy(dtype=float) <= 0).any():
        raise PriceDataError(f"{ticker}: non-positive prices")
    if (bars["high"] < bars["low"]).any():
        raise PriceDataError(f"{ticker}: high below low on at least one bar")


def _normalise(frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Lower-case OHLCV, a sorted DatetimeIndex named 'date', nothing else."""
    out = frame.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [str(c[0]).lower() for c in out.columns]
    else:
        out.columns = [str(c).lower().replace(" ", "_") for c in out.columns]

    keep = [c for c in OHLCV_COLUMNS if c in out.columns]
    out = out.loc[:, keep]
    for col in keep:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out.index = pd.to_datetime(out.index, utc=False, errors="coerce")
    out.index.name = "date"
    out = out[out.index.notna()]
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out = out.dropna(subset=[c for c in ("open", "high", "low", "close") if c in out])
    out.insert(0, "ticker", ticker.upper())
    return out


def _download(ticker: str, period: str, interval: str) -> pd.DataFrame:
    """The only function here that touches the network."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise PriceDataError(
            "yfinance is not installed. Install it with `pip install yfinance`, "
            "or write your own fetcher and pass frames to load_panel directly."
        ) from exc

    raw = yf.download(
        ticker,
        period=period,
        interval=interval,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if raw is None or len(raw) == 0:
        raise PriceDataError(f"{ticker}: no data returned")
    return raw


def read_cached(
    ticker: str,
    cache_dir: Path | str = DEFAULT_CACHE,
    min_rows: int = 60,
) -> Optional[pd.DataFrame]:
    """Return cached bars, or ``None`` if absent. Raises if present but bad."""
    path = cache_path(ticker, cache_dir)
    if not path.exists():
        return None
    bars = pd.read_csv(path, index_col=0, parse_dates=True)
    bars.index.name = "date"
    if "ticker" not in bars.columns:
        bars.insert(0, "ticker", ticker.upper())
    validate_bars(bars, ticker, min_rows=min_rows)
    return bars


def load_prices(
    ticker: str,
    cache_dir: Path | str = DEFAULT_CACHE,
    period: str = "10y",
    interval: str = "1d",
    refresh: bool = False,
    min_rows: int = 60,
) -> pd.DataFrame:
    """Daily bars for one ticker, from cache when available."""
    if not refresh:
        cached = read_cached(ticker, cache_dir, min_rows=min_rows)
        if cached is not None:
            return cached

    bars = _normalise(_download(ticker, period, interval), ticker)
    validate_bars(bars, ticker, min_rows=min_rows)

    path = cache_path(ticker, cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    bars.to_csv(path)
    return bars


def fetch_universe(
    tickers: Sequence[str],
    cache_dir: Path | str = DEFAULT_CACHE,
    period: str = "10y",
    interval: str = "1d",
    refresh: bool = False,
    pause: float = 0.4,
    min_rows: int = 60,
    verbose: bool = True,
) -> FetchReport:
    """Fetch every ticker, recording failures rather than raising.

    Resumable: anything already cached is not re-downloaded unless
    ``refresh`` is set, so re-running after a network drop picks up where it
    stopped.
    """
    report = FetchReport()
    for i, ticker in enumerate(tickers, start=1):
        try:
            if not refresh:
                cached = read_cached(ticker, cache_dir, min_rows=min_rows)
                if cached is not None:
                    report.cached[ticker] = len(cached)
                    if verbose:
                        print(f"[{i}/{len(tickers)}] {ticker}: cached ({len(cached)} rows)")
                    continue

            bars = load_prices(
                ticker, cache_dir, period, interval, refresh=True, min_rows=min_rows
            )
            report.fetched[ticker] = len(bars)
            if verbose:
                print(f"[{i}/{len(tickers)}] {ticker}: {len(bars)} rows")
            if pause:
                time.sleep(pause)
        except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
            report.failed[ticker] = f"{type(exc).__name__}: {exc}"
            if verbose:
                print(f"[{i}/{len(tickers)}] {ticker}: FAILED - {exc}")
    return report


def load_panel(
    tickers: Iterable[str],
    cache_dir: Path | str = DEFAULT_CACHE,
    min_rows: int = 60,
    require_all: bool = False,
) -> dict[str, pd.DataFrame]:
    """Load cached bars for several tickers into ``{ticker: frame}``.

    Does not download. Run :func:`fetch_universe` first.
    """
    out: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    for ticker in tickers:
        bars = read_cached(ticker, cache_dir, min_rows=min_rows)
        if bars is None:
            missing.append(ticker)
        else:
            out[ticker.upper()] = bars
    if missing and require_all:
        raise PriceDataError(
            f"{len(missing)} tickers not cached: {missing[:8]}"
            f"{' ...' if len(missing) > 8 else ''}. Run fetch_universe first."
        )
    return out
