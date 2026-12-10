"""The guard has to fail on known-bad builders, or it is decoration.

Each builder below is a real bug pattern. The tests assert that
``check_no_lookahead`` rejects every one of them and accepts the causal
builder, because a leakage check that only ever passes tells you nothing.
"""

import pandas as pd
import pytest

from causal.diagnose import check_no_lookahead, raise_for_lookahead

# --------------------------------------------------------------------------
# Builders. Each takes a raw frame and returns features indexed by a subset
# of the input index. None of them may call reset_index().
# --------------------------------------------------------------------------


def causal_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Correct: every window is trailing, every shift is positive."""
    p = raw["price"]
    out = pd.DataFrame(index=raw.index)
    out["lag1"] = p.shift(1)
    out["ret1"] = p.pct_change()
    out["ma5"] = p.rolling(5).mean()
    out["ma20"] = p.rolling(20).mean()
    out["vol20"] = p.pct_change().rolling(20).std()
    out["z20"] = (p - p.rolling(20).mean()) / p.rolling(20).std()
    return out.dropna()


def full_sample_zscore(raw: pd.DataFrame) -> pd.DataFrame:
    """Bug: standardised against the whole sample.

    This is the ``StandardScaler().fit_transform(all_rows)`` pattern. The
    mean and standard deviation are computed over data that includes the
    future, so every value moves when the tail is removed.
    """
    p = raw["price"]
    out = pd.DataFrame(index=raw.index)
    out["price_z"] = (p - p.mean()) / p.std()
    return out.dropna()


def centred_window(raw: pd.DataFrame) -> pd.DataFrame:
    """Bug: a centred rolling mean straddles the row it describes."""
    out = pd.DataFrame(index=raw.index)
    out["ma5_centered"] = raw["price"].rolling(5, center=True).mean()
    return out.dropna()


def negative_shift(raw: pd.DataFrame) -> pd.DataFrame:
    """Bug: a feature taken from the next bar."""
    out = pd.DataFrame(index=raw.index)
    out["next_price"] = raw["price"].shift(-1)
    return out.dropna()


def expanding_rank(raw: pd.DataFrame) -> pd.DataFrame:
    """Bug: percentile rank against the full sample rather than the past."""
    out = pd.DataFrame(index=raw.index)
    out["pct_rank"] = raw["price"].rank(pct=True)
    return out.dropna()


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------


def test_causal_builder_passes(prices):
    report = check_no_lookahead(causal_features, prices)
    assert report, report.summary()
    assert report.violations == ()
    # Warm-up drops leading rows, never the most recent one.
    built = causal_features(prices)
    assert built.index[-1] == prices.index[-1]
    assert built.index[0] > prices.index[0]


@pytest.mark.parametrize(
    "builder,expected_kind",
    [
        (full_sample_zscore, "value_changed"),
        (expanding_rank, "value_changed"),
        (centred_window, "final_row_missing"),
        (negative_shift, "final_row_missing"),
    ],
    ids=["full_sample_zscore", "expanding_rank", "centred_window", "negative_shift"],
)
def test_leaky_builders_are_caught(prices, builder, expected_kind):
    report = check_no_lookahead(builder, prices)
    assert not report, f"{builder.__name__} should have been rejected"
    assert expected_kind in {v.kind for v in report.violations}
    assert "LOOKAHEAD DETECTED" in report.summary()


def test_raise_for_lookahead_raises_on_failure(prices):
    with pytest.raises(AssertionError, match="LOOKAHEAD DETECTED"):
        raise_for_lookahead(check_no_lookahead(negative_shift, prices))


def test_raise_for_lookahead_silent_on_pass(prices):
    raise_for_lookahead(check_no_lookahead(causal_features, prices))


def test_builder_must_preserve_index(prices):
    def resets_index(raw: pd.DataFrame) -> pd.DataFrame:
        return causal_features(raw).reset_index(drop=True)

    with pytest.raises(ValueError, match="subset of raw.index"):
        check_no_lookahead(resets_index, prices)


def test_centred_window_is_only_caught_by_the_final_row_rule(prices):
    """Document why the final-row rule exists.

    A centred window never returns a *different* value for a row it emits --
    truncation alone cannot see it. It is caught because it refuses to
    produce the last rows at all. Switching that rule off hides the bug,
    which is exactly why it defaults to on.
    """
    strict = check_no_lookahead(centred_window, prices)
    assert not strict

    lenient = check_no_lookahead(centred_window, prices, require_final_row=False)
    assert lenient, "value comparison alone cannot detect a centred window"
