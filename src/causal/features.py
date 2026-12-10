"""Trailing-only features. Every column uses data at or before its own row.

There is no clever trick here and that is the point. Each feature is a
backward-looking window, so the value at row ``t`` is identical whether you
built it on the full history or stopped the series at ``t``. That property is
not asserted in a comment; it is tested by
:func:`causal.diagnose.check_no_lookahead` in ``tests/test_features.py``.

Targets are not built here. Use :func:`causal.align.make_supervised`, which
shifts the target backwards so it is always strictly ahead of the features.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

__all__ = ["FEATURE_COLUMNS", "build_features", "build_panel_features"]

#: Produced by :func:`build_features`, in order.
FEATURE_COLUMNS: tuple[str, ...] = (
    "ret_1",
    "ret_5",
    "ret_20",
    "log_ret_1",
    "sma_ratio_20",
    "sma_ratio_60",
    "ema_ratio_12_26",
    "rsi_14",
    "macd_hist",
    "vol_20",
    "vol_60",
    "vol_ratio",
    "atr_14_pct",
    "momentum_20",
    "dist_sma20_in_vol",
    "volume_z_60",
)


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Element-wise division where a zero denominator yields NaN, not inf."""
    denom = denominator.where(denominator != 0, other=np.nan)
    return numerator / denom


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder's RSI. Recursive on past values only, so trailing-safe."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()

    rs = _safe_divide(avg_gain, avg_loss)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    # All-gain window: RS is undefined but RSI is unambiguously 100.
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    # Perfectly flat window: neither side dominates.
    rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0), 50.0)
    return rsi


def _atr(bars: pd.DataFrame, window: int = 14) -> pd.Series:
    """Average true range. Uses the prior close, so strictly backward-looking."""
    prior_close = bars["close"].shift(1)
    ranges = pd.concat(
        [
            bars["high"] - bars["low"],
            (bars["high"] - prior_close).abs(),
            (bars["low"] - prior_close).abs(),
        ],
        axis=1,
    )
    true_range = ranges.max(axis=1)
    return true_range.rolling(window, min_periods=window).mean()


def build_features(bars: pd.DataFrame, dropna: bool = True) -> pd.DataFrame:
    """Build trailing features from OHLCV bars.

    Parameters
    ----------
    bars
        Columns ``open, high, low, close, volume``, indexed by date in
        ascending order. A ``ticker`` column is carried through if present.
    dropna
        Drop the leading warm-up rows. The most recent row is always
        retained — if it were not, a feature would be reaching forward.

    Notes
    -----
    Features are expressed as ratios or percentages rather than price levels,
    so they are comparable across names. Feeding raw prices to a
    distance-based model makes the result depend mostly on which stock
    happens to have the largest share price.
    """
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(bars.columns)
    if missing:
        raise KeyError(f"bars is missing columns: {sorted(missing)}")
    if not bars.index.is_monotonic_increasing:
        raise ValueError("bars must be sorted by ascending date")

    close = bars["close"].astype(float)
    volume = bars["volume"].astype(float)
    out = pd.DataFrame(index=bars.index)
    if "ticker" in bars.columns:
        out["ticker"] = bars["ticker"]

    out["ret_1"] = close.pct_change()
    out["ret_5"] = close.pct_change(5)
    out["ret_20"] = close.pct_change(20)
    out["log_ret_1"] = np.log(close).diff()

    sma_20 = close.rolling(20, min_periods=20).mean()
    sma_60 = close.rolling(60, min_periods=60).mean()
    out["sma_ratio_20"] = _safe_divide(close, sma_20) - 1.0
    out["sma_ratio_60"] = _safe_divide(close, sma_60) - 1.0

    ema_12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema_26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    out["ema_ratio_12_26"] = _safe_divide(ema_12, ema_26) - 1.0

    out["rsi_14"] = _rsi(close, 14)

    macd = ema_12 - ema_26
    signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    out["macd_hist"] = _safe_divide(macd - signal, close)

    daily_ret = close.pct_change()
    vol_20 = daily_ret.rolling(20, min_periods=20).std()
    vol_60 = daily_ret.rolling(60, min_periods=60).std()
    out["vol_20"] = vol_20
    out["vol_60"] = vol_60
    out["vol_ratio"] = _safe_divide(vol_20, vol_60)

    out["atr_14_pct"] = _safe_divide(_atr(bars, 14), close)
    out["momentum_20"] = close.pct_change(20) - close.pct_change(5)
    out["dist_sma20_in_vol"] = _safe_divide(_safe_divide(close, sma_20) - 1.0, vol_20)

    vol_mean = volume.rolling(60, min_periods=60).mean()
    vol_std = volume.rolling(60, min_periods=60).std()
    vol_dev = volume - vol_mean
    # A window of identical volumes has zero spread, and the current bar
    # equals the mean, so the deviation is genuinely zero rather than
    # undefined. Without this the column is NaN and the dropna below
    # silently discards the whole ticker.
    out["volume_z_60"] = _safe_divide(vol_dev, vol_std).mask(
        (vol_std == 0) & (vol_dev == 0), 0.0
    )

    ordered = (["ticker"] if "ticker" in out.columns else []) + list(FEATURE_COLUMNS)
    out = out.loc[:, ordered]

    if dropna:
        out = out.dropna(subset=list(FEATURE_COLUMNS))
    return out


def build_panel_features(
    panel: Mapping[str, pd.DataFrame], dropna: bool = True
) -> pd.DataFrame:
    """Stack per-ticker features into one long frame with a MultiIndex.

    The result is indexed by ``(ticker, date)``. Nothing is pooled or
    standardised across tickers here: a cross-sectional transform computed
    over the whole panel would mix information across dates, which is the
    same lookahead problem in a different costume.
    """
    frames = []
    for ticker, bars in panel.items():
        feats = build_features(bars, dropna=dropna)
        if feats.empty:
            continue
        feats = feats.copy()
        feats["ticker"] = ticker
        feats = feats.set_index("ticker", append=True).reorder_levels(["ticker", "date"])
        frames.append(feats)

    if not frames:
        return pd.DataFrame(columns=list(FEATURE_COLUMNS))
    return pd.concat(frames).sort_index()
