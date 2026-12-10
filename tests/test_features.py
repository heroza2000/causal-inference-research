"""The real feature builder must pass the same leakage guard as the toy ones.

These tests use synthetic bars, so they need no network and no cached data.
"""

import numpy as np
import pandas as pd
import pytest

from causal.align import make_supervised, verify_alignment
from causal.diagnose import check_no_lookahead, raise_for_lookahead
from causal.features import FEATURE_COLUMNS, build_features, build_panel_features


def synthetic_bars(n: int = 400, seed: int = 0, ticker: str = "TEST") -> pd.DataFrame:
    """Deterministic OHLCV that behaves like a daily equity series."""
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, n)))
    spread = close * rng.uniform(0.004, 0.02, n)
    open_ = close * (1.0 + rng.normal(0.0, 0.004, n))
    high = np.maximum(open_, close) + spread / 2.0
    low = np.minimum(open_, close) - spread / 2.0
    return pd.DataFrame(
        {
            "ticker": ticker,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.lognormal(15.0, 0.4, n),
        },
        index=pd.bdate_range("2023-01-02", periods=n, name="date"),
    )


@pytest.fixture
def bars() -> pd.DataFrame:
    return synthetic_bars()


def test_builder_is_free_of_lookahead(bars):
    """The whole point. If this fails, no downstream number is trustworthy."""
    report = check_no_lookahead(build_features, bars, columns=FEATURE_COLUMNS)
    raise_for_lookahead(report)
    assert set(report.columns_checked) == set(FEATURE_COLUMNS)


def test_most_recent_row_is_produced(bars):
    """A builder that cannot describe today is reaching into tomorrow."""
    feats = build_features(bars)
    assert feats.index[-1] == bars.index[-1]
    assert feats.index[0] > bars.index[0], "expected a warm-up period"


def test_every_feature_is_finite_after_warmup(bars):
    feats = build_features(bars)
    values = feats[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    assert np.isfinite(values).all(), "non-finite values survived the warm-up drop"


def test_no_feature_is_constant(bars):
    """A constant column consumes a slot and carries no information."""
    feats = build_features(bars)
    for col in FEATURE_COLUMNS:
        assert feats[col].nunique() > 1, f"{col} is constant"


def test_features_are_scale_free(bars):
    """Doubling the share price must not change the features.

    Price levels are not comparable across names; ratios are. A model fed raw
    levels learns which stock is expensive, not which is going up.
    """
    base = build_features(bars)
    scaled_bars = bars.copy()
    for col in ("open", "high", "low", "close"):
        scaled_bars[col] = scaled_bars[col] * 7.3
    scaled = build_features(scaled_bars)

    assert base.index.equals(scaled.index)
    for col in FEATURE_COLUMNS:
        np.testing.assert_allclose(
            base[col].to_numpy(dtype=float),
            scaled[col].to_numpy(dtype=float),
            rtol=1e-9,
            atol=1e-10,
            err_msg=f"{col} changed when prices were rescaled",
        )


def test_rsi_stays_in_range(bars):
    rsi = build_features(bars)["rsi_14"]
    assert rsi.between(0.0, 100.0).all()


def test_rsi_is_100_on_a_monotonic_rise():
    n = 200
    # A plain ndarray, not a Series: a Series carrying its own RangeIndex
    # would be aligned against the DatetimeIndex below and silently become
    # all-NaN.
    close = np.linspace(100.0, 200.0, n)
    bars = pd.DataFrame(
        {
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": np.full(n, 1e6),
        },
        index=pd.bdate_range("2023-01-02", periods=n, name="date"),
    )
    feats = build_features(bars)
    assert not feats.empty, "a flat-volume series must not be dropped entirely"
    assert feats["rsi_14"].iloc[-1] == pytest.approx(100.0)
    # Constant volume means no deviation, which is zero, not missing.
    assert (feats["volume_z_60"] == 0.0).all()


def test_unsorted_bars_are_rejected(bars):
    with pytest.raises(ValueError, match="ascending date"):
        build_features(bars.iloc[::-1])


def test_missing_columns_are_rejected(bars):
    with pytest.raises(KeyError, match="missing columns"):
        build_features(bars.drop(columns=["volume"]))


def test_features_align_with_a_future_target(bars):
    """End to end: features in, target strictly one day ahead."""
    feats = build_features(bars).join(bars["close"])
    X, y = make_supervised(feats, FEATURE_COLUMNS, "close", horizon=1)
    verify_alignment(feats, X, y, "close", horizon=1)
    assert "close" not in X.columns
    assert len(X) == len(feats) - 1


def test_panel_features_are_indexed_by_ticker_and_date():
    panel = {
        "AAA": synthetic_bars(seed=1, ticker="AAA"),
        "BBB": synthetic_bars(seed=2, ticker="BBB"),
    }
    out = build_panel_features(panel)
    assert list(out.index.names) == ["ticker", "date"]
    assert set(out.index.get_level_values("ticker")) == {"AAA", "BBB"}
    assert not out[list(FEATURE_COLUMNS)].isna().any().any()


def test_panel_features_are_computed_per_ticker():
    """One ticker's history must not influence another's features."""
    aaa = synthetic_bars(seed=1, ticker="AAA")
    alone = build_features(aaa)
    together = build_panel_features(
        {"AAA": aaa, "BBB": synthetic_bars(seed=2, ticker="BBB")}
    ).xs("AAA", level="ticker")

    for col in FEATURE_COLUMNS:
        np.testing.assert_allclose(
            alone[col].to_numpy(dtype=float),
            together[col].to_numpy(dtype=float),
            rtol=1e-12,
            err_msg=f"{col} for AAA changed when BBB was in the panel",
        )
