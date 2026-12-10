"""Diagnostics that can fail: leakage, overlap, covariate balance.

The most useful thing in this module is :func:`check_no_lookahead`. It tests a
property that is cheap to verify and catastrophic to get wrong: a feature
computed at time ``t`` must not change when you delete everything after ``t``.

If it does change, the feature saw the future. Centred rolling windows,
full-sample scalers, a label built from the current bar, a model fitted on all
rows and then asked to "predict" one of them -- every one of those shows up
here as a mismatch, and none of them shows up as an exception at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "LookaheadViolation",
    "LookaheadReport",
    "check_no_lookahead",
    "raise_for_lookahead",
    "standardised_differences",
    "overlap_summary",
]

FrameBuilder = Callable[[pd.DataFrame], pd.DataFrame]


@dataclass(frozen=True)
class LookaheadViolation:
    column: str
    cutoff: int
    truncated_value: object = None
    full_value: object = None
    kind: str = "value_changed"

    def __str__(self) -> str:
        if self.kind == "final_row_missing":
            return (
                "the builder cannot produce a value for the last row of the "
                "input, so it requires data from beyond it (a centred window, "
                "a negative shift, or a future-dated column)"
            )
        return (
            f"column {self.column!r} at cutoff {self.cutoff}: "
            f"{self.truncated_value!r} when built on data up to that row, "
            f"{self.full_value!r} when built on the full series"
        )


@dataclass(frozen=True)
class LookaheadReport:
    ok: bool
    violations: tuple[LookaheadViolation, ...] = ()
    cutoffs: tuple[int, ...] = ()
    columns_checked: tuple[str, ...] = field(default=())

    def __bool__(self) -> bool:
        return self.ok

    @property
    def offending_columns(self) -> tuple[str, ...]:
        seen: list[str] = []
        for v in self.violations:
            if v.column not in seen:
                seen.append(v.column)
        return tuple(seen)

    def summary(self) -> str:
        if self.ok:
            return (
                f"no lookahead detected across {len(self.cutoffs)} cutoffs "
                f"and {len(self.columns_checked)} columns"
            )
        lines = [
            f"LOOKAHEAD DETECTED in {len(self.offending_columns)} column(s): "
            f"{', '.join(self.offending_columns)}"
        ]
        lines.extend(f"  - {v}" for v in self.violations[:10])
        if len(self.violations) > 10:
            lines.append(f"  ... and {len(self.violations) - 10} more")
        return "\n".join(lines)


def _to_float(value: object) -> Optional[float]:
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return out


def _to_float_series(series: pd.Series) -> Optional[np.ndarray]:
    """Return ``series`` as a float array, or ``None`` if it is not numeric."""
    if series.dtype == bool:
        return series.to_numpy(dtype=float)
    try:
        return series.to_numpy(dtype=float)
    except (TypeError, ValueError):
        return None


def check_no_lookahead(
    build_fn: FrameBuilder,
    raw: pd.DataFrame,
    cutoffs: Optional[Sequence[int]] = None,
    columns: Optional[Iterable[str]] = None,
    atol: float = 1e-10,
    rtol: float = 1e-8,
    require_final_row: bool = True,
) -> LookaheadReport:
    """Check that ``build_fn`` never uses data from after the row it describes.

    ``build_fn`` takes a raw frame and returns a feature frame whose index is a
    subset of the input index. Two independent things are checked.

    **Values must not change under truncation.** For each cutoff ``k`` the
    features are rebuilt on ``raw.iloc[:k + 1]`` and every row the two builds
    share is compared. This catches full-sample statistics -- a scaler fitted
    on all rows, a z-score against the global mean, a model fitted on the whole
    series -- because deleting the tail moves those numbers.

    **The final row must be producible.** A causal feature can always be
    computed for the most recent observation once its warm-up is satisfied. A
    centred rolling window or a negative shift cannot, so it silently emits
    nothing for the last rows. Leading warm-up gaps are fine and expected;
    a *trailing* gap means the builder wants the future. Set
    ``require_final_row=False`` only if the frame deliberately carries a
    future-dated target column, and prefer :func:`causal.align.make_supervised`
    for that instead.

    Returns a :class:`LookaheadReport`, which is falsy when violations exist,
    so ``assert check_no_lookahead(...)`` reads naturally in a test.
    """
    if not isinstance(raw, pd.DataFrame):
        raise TypeError("raw must be a pandas DataFrame")
    n = len(raw)
    if n < 10:
        raise ValueError("need at least 10 rows to check for lookahead")

    full = build_fn(raw)
    if not isinstance(full, pd.DataFrame):
        raise TypeError("build_fn must return a pandas DataFrame")
    if not full.index.isin(raw.index).all():
        raise ValueError(
            "build_fn must return rows indexed by a subset of raw.index; "
            "do not call reset_index() inside the builder"
        )

    if cutoffs is None:
        fractions = (0.4, 0.6, 0.75, 0.9)
        cutoffs = sorted({max(int(n * f), 1) for f in fractions})

    checked: list[str] = []
    violations: list[LookaheadViolation] = []

    if require_final_row and (len(full) == 0 or full.index[-1] != raw.index[-1]):
        violations.append(
            LookaheadViolation(
                column="<frame>", cutoff=-1, kind="final_row_missing"
            )
        )

    for cutoff in cutoffs:
        if cutoff >= n:
            continue
        trunc = build_fn(raw.iloc[: cutoff + 1])
        if len(trunc) == 0:
            continue

        shared_idx = trunc.index.intersection(full.index)
        if len(shared_idx) == 0:
            continue

        shared_cols = [c for c in trunc.columns if c in full.columns]
        if columns is not None:
            wanted = set(columns)
            shared_cols = [c for c in shared_cols if c in wanted]

        for col in shared_cols:
            if col not in checked:
                checked.append(col)

            left = trunc.loc[shared_idx, col]
            right = full.loc[shared_idx, col]

            fl, fr = _to_float_series(left), _to_float_series(right)
            if fl is not None and fr is not None:
                bad = ~np.isclose(fl, fr, atol=atol, rtol=rtol, equal_nan=True)
            else:
                both_na = left.isna().to_numpy() & right.isna().to_numpy()
                bad = (left.to_numpy() != right.to_numpy()) & ~both_na

            if bad.any():
                first = int(np.argmax(bad))
                violations.append(
                    LookaheadViolation(
                        column=col,
                        cutoff=cutoff,
                        truncated_value=left.iloc[first],
                        full_value=right.iloc[first],
                    )
                )

    return LookaheadReport(
        ok=not violations,
        violations=tuple(violations),
        cutoffs=tuple(int(c) for c in cutoffs),
        columns_checked=tuple(checked),
    )


def raise_for_lookahead(report: LookaheadReport) -> None:
    """Raise ``AssertionError`` with a readable summary if ``report`` failed."""
    if not report.ok:
        raise AssertionError(report.summary())


def standardised_differences(
    t: np.ndarray, X: np.ndarray, names: Optional[Sequence[str]] = None
) -> pd.DataFrame:
    """Standardised mean differences per covariate, treated vs control.

    A common rule of thumb treats |SMD| above 0.1 as meaningful imbalance.
    Large values on the raw data are expected in a confounded design; the
    point is to compare before and after weighting.
    """
    t = np.asarray(t, dtype=float)
    X = np.asarray(X, dtype=float).reshape(len(t), -1)
    if names is None:
        names = [f"x{i + 1}" for i in range(X.shape[1])]
    if len(names) != X.shape[1]:
        raise ValueError("names length must match the number of columns in X")

    treated, control = X[t == 1], X[t == 0]
    m1, m0 = treated.mean(axis=0), control.mean(axis=0)
    v1, v0 = treated.var(axis=0, ddof=1), control.var(axis=0, ddof=1)
    pooled = np.sqrt((v1 + v0) / 2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        smd = np.where(pooled > 0, (m1 - m0) / pooled, 0.0)

    return pd.DataFrame(
        {
            "covariate": list(names),
            "mean_treated": m1,
            "mean_control": m0,
            "smd": smd,
            "imbalanced": np.abs(smd) > 0.1,
        }
    )


def overlap_summary(propensity: np.ndarray, trim: float = 0.01) -> dict[str, float]:
    """Positivity diagnostics for a fitted propensity score."""
    e = np.asarray(propensity, dtype=float)
    return {
        "min": float(e.min()),
        "max": float(e.max()),
        "p01": float(np.quantile(e, 0.01)),
        "p99": float(np.quantile(e, 0.99)),
        "share_below_trim": float(np.mean(e < trim)),
        "share_above_trim": float(np.mean(e > 1.0 - trim)),
    }
