"""`make_supervised` must put the target strictly in the future."""

import numpy as np
import pandas as pd
import pytest

from causal.align import make_supervised, verify_alignment


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 120
    return pd.DataFrame(
        {
            "feat_a": rng.normal(size=n),
            "feat_b": rng.normal(size=n),
            "close": np.arange(n, dtype=float) * 1.5,
        },
        index=pd.RangeIndex(n, name="bar"),
    )


def test_target_is_one_step_ahead(frame):
    X, y = make_supervised(frame, ["feat_a", "feat_b"], "close", horizon=1)
    verify_alignment(frame, X, y, "close", horizon=1)
    # First target is the close of the *second* bar, not the first.
    assert y.iloc[0] == frame["close"].iloc[1]
    assert y.name == "close_t+1"


@pytest.mark.parametrize("horizon", [1, 2, 5, 20])
def test_alignment_holds_at_every_horizon(frame, horizon):
    X, y = make_supervised(frame, ["feat_a"], "close", horizon=horizon)
    verify_alignment(frame, X, y, "close", horizon=horizon)
    assert len(X) == len(frame) - horizon


def test_target_column_cannot_be_a_feature(frame):
    with pytest.raises(ValueError, match="can never be a feature"):
        make_supervised(frame, ["feat_a", "close"], "close", horizon=1)


def test_horizon_zero_is_rejected(frame):
    with pytest.raises(ValueError, match="target leakage"):
        make_supervised(frame, ["feat_a"], "close", horizon=0)


def test_missing_columns_raise(frame):
    with pytest.raises(KeyError, match="not in frame"):
        make_supervised(frame, ["feat_a", "nope"], "close")


def test_horizon_longer_than_frame_raises(frame):
    with pytest.raises(ValueError, match="shorter than the horizon"):
        make_supervised(frame.iloc[:3], ["feat_a"], "close", horizon=5)


def test_verify_alignment_catches_a_contemporaneous_target(frame):
    """The ML-Ensemble bug: target taken from the same row as the features."""
    X = frame[["feat_a", "feat_b"]].iloc[:-1]
    y_wrong = frame["close"].iloc[:-1]  # same row, not the next one

    with pytest.raises(AssertionError, match="misalignment"):
        verify_alignment(frame, X, y_wrong, "close", horizon=1)


def test_verify_alignment_catches_index_mismatch(frame):
    X, y = make_supervised(frame, ["feat_a"], "close", horizon=1)
    shifted = y.set_axis(y.index + 1000)
    with pytest.raises(AssertionError, match="indices differ"):
        verify_alignment(frame, X, shifted, "close", horizon=1)


def test_verify_alignment_catches_length_mismatch(frame):
    X, y = make_supervised(frame, ["feat_a"], "close", horizon=1)
    with pytest.raises(AssertionError, match="rows"):
        verify_alignment(frame, X, y.iloc[1:], "close", horizon=1)


def test_no_future_rows_survive(frame):
    """The tail that has no future target must be dropped, not filled."""
    X, y = make_supervised(frame, ["feat_a"], "close", horizon=3)
    assert y.notna().all()
    assert frame.index[-1] not in X.index
    assert X.index[-1] == frame.index[-4]
