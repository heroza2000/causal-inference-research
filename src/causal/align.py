"""Supervised-learning alignment that makes label leakage structurally hard.

The failure this module exists to prevent is not exotic. You build indicators
from the close of bar ``t``, you label bar ``t`` by whether its own return was
positive, you fit, and you get an impressive number -- because the label was
inside the features the whole time. Nothing raises. The output file looks fine.

:func:`make_supervised` removes the opportunity. The target is *constructed* by
shifting backwards, so it always refers to a later row than the features, and
the unusable tail is dropped. Correct alignment stops being something you have
to remember.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

__all__ = ["make_supervised", "verify_alignment"]


def make_supervised(
    frame: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    horizon: int = 1,
    dropna: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(X, y)`` where ``y`` sits exactly ``horizon`` rows ahead of ``X``.

    Parameters
    ----------
    frame
        Time-ordered rows. The caller is responsible for the ordering; this
        function does not sort, because silently reordering a panel is worse
        than failing.
    feature_cols
        Columns to use as features. ``target_col`` may not be among them --
        that is the whole point -- and an overlap raises.
    target_col
        Column whose *future* value becomes the target.
    horizon
        How many rows ahead the target lives. Must be at least 1.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1; a horizon of 0 is target leakage")

    feature_cols = list(feature_cols)
    if target_col in feature_cols:
        raise ValueError(
            f"{target_col!r} appears in feature_cols; the target's own "
            "contemporaneous value can never be a feature"
        )
    missing = [c for c in feature_cols + [target_col] if c not in frame.columns]
    if missing:
        raise KeyError(f"columns not in frame: {missing}")
    if len(frame) <= horizon:
        raise ValueError("frame is shorter than the horizon")

    out = frame.loc[:, feature_cols].copy()
    sentinel = "__target_shifted__"
    out[sentinel] = frame[target_col].shift(-horizon)

    if dropna:
        out = out.dropna()
    y = out.pop(sentinel)
    y.name = f"{target_col}_t+{horizon}"
    return out, y


def verify_alignment(
    frame: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    target_col: str,
    horizon: int = 1,
    n_checks: int = 25,
) -> None:
    """Assert that each ``y`` value really is the target ``horizon`` rows later.

    Raises ``AssertionError`` on the first mismatch. Cheap enough to run in a
    test for every dataset you build.
    """
    if len(X) != len(y):
        raise AssertionError(f"X has {len(X)} rows, y has {len(y)}")
    if not X.index.equals(y.index):
        raise AssertionError("X and y indices differ")

    positions = {idx: i for i, idx in enumerate(frame.index)}
    source = frame[target_col].to_numpy()

    sample = X.index if len(X) <= n_checks else X.index[
        np.linspace(0, len(X) - 1, n_checks).astype(int)
    ]
    for idx in sample:
        pos = positions[idx]
        expected = source[pos + horizon]
        actual = y.loc[idx]
        if pd.isna(expected) and pd.isna(actual):
            continue
        if not np.isclose(float(expected), float(actual), rtol=1e-12, atol=1e-12):
            raise AssertionError(
                f"misalignment at index {idx!r}: y={actual!r} but "
                f"{target_col}[{pos + horizon}]={expected!r}"
            )
