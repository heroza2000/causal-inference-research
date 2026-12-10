"""Synthetic data generators with a known ground-truth causal effect.

Every generator here returns a :class:`SyntheticDataset` whose ``true_ate`` is
known by construction. That is the point of this module: an estimator can be
*wrong* here, verifiably, which is not something observational data can tell
you. Treat these as the unit tests of the research programme.

Design notes
------------
* Effects are additive and constant, so the ATE equals the structural
  coefficient exactly. Heterogeneous-effect designs belong in a later version.
* Every generator takes an explicit ``seed`` and uses
  :func:`numpy.random.default_rng`. No global seeding, no hidden state.
* Overlap is deliberately kept reasonable (propensities roughly in 0.05-0.95)
  so that positivity failures do not silently dominate the comparison. Use
  ``confounding`` to push the design toward poor overlap on purpose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

__all__ = [
    "SyntheticDataset",
    "make_confounded",
    "make_iv",
    "make_timeseries",
]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    # Numerically stable logistic.
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


@dataclass(frozen=True)
class SyntheticDataset:
    """A generated dataset together with the truth that generated it."""

    data: pd.DataFrame
    true_ate: float
    treatment: str
    outcome: str
    confounders: tuple[str, ...]
    design: str
    seed: int
    instrument: Optional[str] = None
    notes: str = ""

    @property
    def y(self) -> np.ndarray:
        return self.data[self.outcome].to_numpy(dtype=float)

    @property
    def t(self) -> np.ndarray:
        return self.data[self.treatment].to_numpy(dtype=float)

    @property
    def X(self) -> np.ndarray:
        return self.data[list(self.confounders)].to_numpy(dtype=float)

    @property
    def z(self) -> np.ndarray:
        if self.instrument is None:
            raise ValueError(f"design {self.design!r} has no instrument")
        return self.data[self.instrument].to_numpy(dtype=float)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"SyntheticDataset(design={self.design!r}, n={len(self.data)}, "
            f"true_ate={self.true_ate:.4f}, seed={self.seed})"
        )


def make_confounded(
    n: int = 2000,
    p: int = 5,
    tau: float = 2.0,
    confounding: float = 1.0,
    noise: float = 1.0,
    seed: int = 0,
) -> SyntheticDataset:
    """Classic backdoor design: ``X`` causes both treatment and outcome.

    ``T | X ~ Bernoulli(sigmoid(X a))`` and ``Y = tau T + X b + eps``.

    The ATE is exactly ``tau``. A difference in means is biased because the
    treated and control groups differ in ``X``; adjusting for ``X`` (by
    regression, weighting, or both) identifies the effect.
    """
    if p < 1:
        raise ValueError("p must be >= 1")
    rng = np.random.default_rng(seed)

    X = rng.normal(size=(n, p))
    a = np.linspace(0.8, -0.8, p) * confounding
    b = np.linspace(1.5, 0.5, p)

    propensity = _sigmoid(X @ a)
    t = rng.binomial(1, propensity).astype(float)
    eps = rng.normal(scale=noise, size=n)
    y = tau * t + X @ b + eps

    cols = {f"x{i + 1}": X[:, i] for i in range(p)}
    cols["treatment"] = t
    cols["outcome"] = y
    cols["_true_propensity"] = propensity

    return SyntheticDataset(
        data=pd.DataFrame(cols),
        true_ate=float(tau),
        treatment="treatment",
        outcome="outcome",
        confounders=tuple(f"x{i + 1}" for i in range(p)),
        design="confounded",
        seed=seed,
        notes=(
            "Backdoor-identified. `_true_propensity` is included for "
            "diagnostics only and must never be used as a feature."
        ),
    )


def make_iv(
    n: int = 4000,
    p: int = 3,
    tau: float = 1.5,
    instrument_strength: float = 1.0,
    confounding: float = 2.0,
    noise: float = 1.0,
    seed: int = 0,
) -> SyntheticDataset:
    """Instrumental-variable design with an *unobserved* confounder ``U``.

    ``T = pi Z + U + X c + v`` and ``Y = tau T + confounding U + X b + eps``.

    ``U`` is deliberately not returned in ``data``, so no amount of
    adjustment on the observed covariates recovers ``tau``. Only an estimator
    that uses ``Z`` can. The ATE is exactly ``tau``.
    """
    rng = np.random.default_rng(seed)

    X = rng.normal(size=(n, p))
    b = np.linspace(1.0, 0.4, p)
    z = rng.normal(size=n)
    u = rng.normal(size=n)  # unobserved
    v = rng.normal(scale=0.5, size=n)

    t = instrument_strength * z + u + X @ (0.3 * b) + v
    eps = rng.normal(scale=noise, size=n)
    y = tau * t + confounding * u + X @ b + eps

    cols = {f"x{i + 1}": X[:, i] for i in range(p)}
    cols["instrument"] = z
    cols["treatment"] = t
    cols["outcome"] = y

    return SyntheticDataset(
        data=pd.DataFrame(cols),
        true_ate=float(tau),
        treatment="treatment",
        outcome="outcome",
        confounders=tuple(f"x{i + 1}" for i in range(p)),
        design="iv",
        seed=seed,
        instrument="instrument",
        notes=(
            "Continuous treatment with an unobserved confounder U omitted "
            "from `data` on purpose. Regression adjustment is biased here by "
            "construction; that is the test."
        ),
    )


def make_timeseries(
    n: int = 1500,
    p: int = 3,
    tau: float = 0.8,
    phi: float = 0.5,
    noise: float = 1.0,
    seed: int = 0,
) -> SyntheticDataset:
    """Autocorrelated series where treatment acts with a one-period lag.

    ``Y_t = phi Y_{t-1} + tau T_{t-1} + X_t b + eps_t``

    The returned frame is already aligned: row ``t`` carries ``t_lag1`` and
    ``y_lag1``, both strictly from the past, and the unusable first row is
    dropped. The effect of ``t_lag1`` on ``outcome`` is exactly ``tau``.

    This design exists because the common failure in financial pipelines is
    not a wrong estimator but a misaligned label -- regressing an outcome on
    a "feature" that already contains it. See
    :func:`causal.diagnose.check_no_lookahead`.
    """
    if not -1.0 < phi < 1.0:
        raise ValueError("phi must lie in (-1, 1) for a stationary series")
    rng = np.random.default_rng(seed)

    X = rng.normal(size=(n, p))
    b = np.linspace(0.6, 0.2, p)
    t_raw = rng.binomial(1, 0.5, size=n).astype(float)
    eps = rng.normal(scale=noise, size=n)

    y = np.zeros(n)
    for i in range(1, n):
        y[i] = phi * y[i - 1] + tau * t_raw[i - 1] + X[i] @ b + eps[i]

    cols = {f"x{i + 1}": X[:, i] for i in range(p)}
    cols["treatment_now"] = t_raw
    cols["outcome"] = y
    frame = pd.DataFrame(cols)
    frame["t_lag1"] = frame["treatment_now"].shift(1)
    frame["y_lag1"] = frame["outcome"].shift(1)
    frame = frame.iloc[1:].reset_index(drop=True)

    return SyntheticDataset(
        data=frame,
        true_ate=float(tau),
        treatment="t_lag1",
        outcome="outcome",
        confounders=tuple(list(f"x{i + 1}" for i in range(p)) + ["y_lag1"]),
        design="timeseries",
        seed=seed,
        notes=(
            "Treatment acts with a one-period lag. `treatment_now` is the "
            "contemporaneous draw and is NOT a valid feature for `outcome`; "
            "it is kept only so leakage tests can use it as a known-bad case."
        ),
    )
