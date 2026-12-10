"""Effect estimators returning typed results with standard errors.

Each estimator returns an :class:`EffectEstimate` carrying the point estimate,
a standard error, the method name, and enough diagnostics to argue about the
number later. Nothing here returns a bare float, because a bare float invites
being pasted into a ranking without its uncertainty.

:func:`diff_in_means` is included deliberately as a *biased* baseline. Keeping
a known-wrong estimator in the library gives the test suite something to prove
bias against, which is how you demonstrate that adjustment is doing work.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold

__all__ = [
    "EffectEstimate",
    "diff_in_means",
    "ols_adjust",
    "ipw",
    "aipw",
    "iv_2sls",
]


@dataclass(frozen=True)
class EffectEstimate:
    """A point estimate with its uncertainty and provenance."""

    estimate: float
    std_error: float
    method: str
    n: int
    ci_level: float = 0.95
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def ci(self) -> tuple[float, float]:
        """Normal-approximation confidence interval."""
        z = float(stats.norm.ppf(0.5 + self.ci_level / 2.0))
        half = z * self.std_error
        return (self.estimate - half, self.estimate + half)

    def covers(self, value: float) -> bool:
        """Whether ``value`` falls inside the interval."""
        lo, hi = self.ci
        return bool(lo <= value <= hi)

    def bias_against(self, truth: float) -> float:
        return float(self.estimate - truth)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        lo, hi = self.ci
        return (
            f"{self.method}: {self.estimate:.4f} "
            f"(se {self.std_error:.4f}, {int(self.ci_level * 100)}% CI "
            f"[{lo:.4f}, {hi:.4f}], n={self.n})"
        )


def _as_2d(X: Optional[np.ndarray], n: int) -> np.ndarray:
    if X is None:
        return np.empty((n, 0))
    X = np.asarray(X, dtype=float)
    return X.reshape(n, -1)


def _ols_with_robust_se(
    design: np.ndarray, y: np.ndarray, index: int
) -> tuple[float, float]:
    """OLS coefficient at ``index`` with an HC1 robust standard error."""
    n, k = design.shape
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    xtx_inv = np.linalg.pinv(design.T @ design)
    meat = design.T @ (design * (resid**2)[:, None])
    cov = xtx_inv @ meat @ xtx_inv * (n / max(n - k, 1))
    return float(beta[index]), float(np.sqrt(max(cov[index, index], 0.0)))


def diff_in_means(y: np.ndarray, t: np.ndarray) -> EffectEstimate:
    """Unadjusted difference in group means. Biased under confounding."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    treated, control = y[t == 1], y[t == 0]
    if len(treated) < 2 or len(control) < 2:
        raise ValueError("need at least 2 observations in each arm")

    est = float(treated.mean() - control.mean())
    se = float(
        np.sqrt(
            treated.var(ddof=1) / len(treated) + control.var(ddof=1) / len(control)
        )
    )
    return EffectEstimate(
        estimate=est,
        std_error=se,
        method="diff_in_means",
        n=len(y),
        diagnostics={
            "n_treated": int(len(treated)),
            "n_control": int(len(control)),
            "warning": "unadjusted; biased whenever treatment depends on covariates",
        },
    )


def ols_adjust(y: np.ndarray, t: np.ndarray, X: np.ndarray) -> EffectEstimate:
    """Regression adjustment: coefficient on treatment in ``Y ~ 1 + T + X``."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    n = len(y)
    Xm = _as_2d(X, n)
    design = np.column_stack([np.ones(n), t, Xm])
    est, se = _ols_with_robust_se(design, y, index=1)
    return EffectEstimate(
        estimate=est,
        std_error=se,
        method="ols_adjust",
        n=n,
        diagnostics={"n_covariates": Xm.shape[1], "se_type": "HC1"},
    )


def _fit_propensity(X: np.ndarray, t: np.ndarray, seed: int) -> np.ndarray:
    model = LogisticRegression(max_iter=2000, random_state=seed)
    model.fit(X, t.astype(int))
    return model.predict_proba(X)[:, 1]


def ipw(
    y: np.ndarray,
    t: np.ndarray,
    X: np.ndarray,
    trim: float = 0.01,
    seed: int = 0,
) -> EffectEstimate:
    """Stabilised (Hajek) inverse-probability weighting.

    The standard error treats the fitted propensity score as fixed, which
    understates uncertainty. Prefer :func:`aipw` when you need an interval you
    intend to defend; this one is here for comparison and diagnostics.
    """
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    n = len(y)
    Xm = _as_2d(X, n)

    e = np.clip(_fit_propensity(Xm, t, seed), trim, 1.0 - trim)
    w1 = t / e
    w0 = (1.0 - t) / (1.0 - e)
    mean_w1, mean_w0 = w1.mean(), w0.mean()

    mu1 = float((w1 * y).sum() / w1.sum())
    mu0 = float((w0 * y).sum() / w0.sum())
    est = mu1 - mu0

    psi = w1 * (y - mu1) / mean_w1 - w0 * (y - mu0) / mean_w0
    se = float(psi.std(ddof=1) / np.sqrt(n))

    ess_treated = float(w1.sum() ** 2 / np.sum(w1**2))
    ess_control = float(w0.sum() ** 2 / np.sum(w0**2))
    return EffectEstimate(
        estimate=est,
        std_error=se,
        method="ipw",
        n=n,
        diagnostics={
            "propensity_min": float(e.min()),
            "propensity_max": float(e.max()),
            "effective_n_treated": ess_treated,
            "effective_n_control": ess_control,
            "trim": trim,
            "se_caveat": "propensity treated as fixed; SE is optimistic",
        },
    )


def aipw(
    y: np.ndarray,
    t: np.ndarray,
    X: np.ndarray,
    n_splits: int = 5,
    trim: float = 0.01,
    seed: int = 0,
    alpha: float = 1.0,
) -> EffectEstimate:
    """Augmented IPW (doubly robust) with cross-fitted nuisance models.

    Consistent if *either* the propensity model or the outcome models are
    correct, and the influence-function standard error is honest about the
    cross-fitting. This is the default estimator to reach for.
    """
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    n = len(y)
    Xm = _as_2d(X, n)
    if Xm.shape[1] == 0:
        raise ValueError("aipw requires at least one covariate")

    e = np.zeros(n)
    mu1 = np.zeros(n)
    mu0 = np.zeros(n)

    folds = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, test_idx in folds.split(Xm):
        t_tr = t[train_idx]
        if len(np.unique(t_tr)) < 2:
            raise ValueError("a fold contains only one treatment arm")

        ps = LogisticRegression(max_iter=2000, random_state=seed)
        ps.fit(Xm[train_idx], t_tr.astype(int))
        e[test_idx] = ps.predict_proba(Xm[test_idx])[:, 1]

        treated = train_idx[t_tr == 1]
        control = train_idx[t_tr == 0]
        m1 = Ridge(alpha=alpha).fit(Xm[treated], y[treated])
        m0 = Ridge(alpha=alpha).fit(Xm[control], y[control])
        mu1[test_idx] = m1.predict(Xm[test_idx])
        mu0[test_idx] = m0.predict(Xm[test_idx])

    e = np.clip(e, trim, 1.0 - trim)
    psi = (
        mu1
        - mu0
        + t * (y - mu1) / e
        - (1.0 - t) * (y - mu0) / (1.0 - e)
    )
    est = float(psi.mean())
    se = float(psi.std(ddof=1) / np.sqrt(n))

    return EffectEstimate(
        estimate=est,
        std_error=se,
        method="aipw",
        n=n,
        diagnostics={
            "n_splits": n_splits,
            "propensity_min": float(e.min()),
            "propensity_max": float(e.max()),
            "trim": trim,
            "cross_fitted": True,
        },
    )


def iv_2sls(
    y: np.ndarray,
    t: np.ndarray,
    z: np.ndarray,
    X: Optional[np.ndarray] = None,
) -> EffectEstimate:
    """Just-identified two-stage least squares with one instrument.

    Reports the first-stage F statistic on the excluded instrument. A value
    below roughly 10 means the instrument is weak and the second-stage
    interval should not be trusted regardless of how tight it looks.
    """
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    z = np.asarray(z, dtype=float)
    n = len(y)
    Xm = _as_2d(X, n)
    exog = np.column_stack([np.ones(n), Xm])

    D = np.column_stack([t, exog])  # endogenous regressor first
    Z = np.column_stack([z, exog])

    # First stage, for the instrument-strength diagnostic.
    fs_coef, fs_se = _ols_with_robust_se(Z, t, index=0)
    first_stage_f = float((fs_coef / fs_se) ** 2) if fs_se > 0 else float("inf")

    # Projection of D onto the instrument space, without forming Z Z' (n x n).
    ztz_inv = np.linalg.pinv(Z.T @ Z)
    D_hat = Z @ (ztz_inv @ (Z.T @ D))

    dtd_inv = np.linalg.pinv(D_hat.T @ D_hat)
    beta = dtd_inv @ (D_hat.T @ y)
    resid = y - D @ beta
    k = D.shape[1]
    sigma2 = float(resid @ resid / max(n - k, 1))
    cov = sigma2 * dtd_inv
    est = float(beta[0])
    se = float(np.sqrt(max(cov[0, 0], 0.0)))

    return EffectEstimate(
        estimate=est,
        std_error=se,
        method="iv_2sls",
        n=n,
        diagnostics={
            "first_stage_coef": fs_coef,
            "first_stage_f": first_stage_f,
            "weak_instrument": bool(first_stage_f < 10.0),
            "n_covariates": Xm.shape[1],
        },
    )
