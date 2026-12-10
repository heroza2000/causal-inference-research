"""Cache and validation behaviour. No network: `_download` is never called."""

import numpy as np
import pandas as pd
import pytest

from causal.data import (
    FetchReport,
    PriceDataError,
    cache_path,
    load_panel,
    read_cached,
    validate_bars,
)
from tests.test_features import synthetic_bars


@pytest.fixture
def cache(tmp_path):
    """A cache directory holding two valid tickers."""
    for ticker, seed in (("AAA", 1), ("BBB", 2)):
        bars = synthetic_bars(n=300, seed=seed, ticker=ticker)
        path = cache_path(ticker, tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        bars.to_csv(path)
    return tmp_path


def test_round_trips_through_the_cache(cache):
    bars = read_cached("AAA", cache)
    assert bars is not None
    assert len(bars) == 300
    assert isinstance(bars.index, pd.DatetimeIndex)
    assert bars.index.is_monotonic_increasing


def test_absent_ticker_returns_none(cache):
    assert read_cached("ZZZ", cache) is None


def test_load_panel_skips_missing_by_default(cache):
    panel = load_panel(["AAA", "BBB", "ZZZ"], cache)
    assert set(panel) == {"AAA", "BBB"}


def test_load_panel_can_demand_everything(cache):
    with pytest.raises(PriceDataError, match="not cached"):
        load_panel(["AAA", "ZZZ"], cache, require_all=True)


# --------------------------------------------------------------------------
# Validation. Each case is a way a cached file goes bad in practice.
# --------------------------------------------------------------------------


def test_short_series_is_rejected():
    with pytest.raises(PriceDataError, match="need 60"):
        validate_bars(synthetic_bars(n=10), "AAA")


def test_unsorted_dates_are_rejected():
    with pytest.raises(PriceDataError, match="ascending order"):
        validate_bars(synthetic_bars(n=100).iloc[::-1], "AAA")


def test_duplicate_dates_are_rejected():
    bars = synthetic_bars(n=100)
    with pytest.raises(PriceDataError, match="duplicate dates"):
        validate_bars(pd.concat([bars, bars.iloc[[50]]]).sort_index(), "AAA")


def test_non_positive_prices_are_rejected():
    bars = synthetic_bars(n=100)
    bars.iloc[40, bars.columns.get_loc("close")] = 0.0
    with pytest.raises(PriceDataError, match="non-positive"):
        validate_bars(bars, "AAA")


def test_nan_prices_are_rejected():
    bars = synthetic_bars(n=100)
    bars.iloc[40, bars.columns.get_loc("close")] = np.nan
    with pytest.raises(PriceDataError, match="non-finite"):
        validate_bars(bars, "AAA")


def test_high_below_low_is_rejected():
    bars = synthetic_bars(n=100)
    row = 40
    bars.iloc[row, bars.columns.get_loc("high")] = 1.0
    bars.iloc[row, bars.columns.get_loc("low")] = 2.0
    with pytest.raises(PriceDataError, match="high below low"):
        validate_bars(bars, "AAA")


def test_missing_column_is_rejected():
    with pytest.raises(PriceDataError, match="missing columns"):
        validate_bars(synthetic_bars(n=100).drop(columns=["volume"]), "AAA")


def test_a_corrupt_cache_file_raises_rather_than_returning_junk(cache):
    """Validation runs on read, not only on write."""
    path = cache_path("AAA", cache)
    bars = pd.read_csv(path, index_col=0, parse_dates=True)
    bars.iloc[5, bars.columns.get_loc("close")] = -1.0
    bars.to_csv(path)

    with pytest.raises(PriceDataError, match="non-positive"):
        read_cached("AAA", cache)


# --------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------


def test_report_counts_and_flags_failures():
    report = FetchReport(
        fetched={"AAA": 300}, cached={"BBB": 250}, failed={"ZZZ": "no data"}
    )
    assert report.n_available == 2
    assert not report.ok
    assert "1 FAILED" in report.summary()
    assert "ZZZ" in report.summary()


def test_a_clean_report_is_ok():
    report = FetchReport(fetched={"AAA": 300})
    assert report.ok
    assert "FAILED" not in report.summary()
