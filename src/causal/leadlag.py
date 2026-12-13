"""Pairwise Granger tests for lead-lag structure, with the market factor removed.

What this is, stated plainly, because the distinction is the whole point:

Granger causality is **predictive precedence**, not structural causation. The
test asks whether the past of X improves a forecast of Y beyond Y's own past.
A significant result is consistent with X causing Y, and equally consistent
with both responding to something unobserved, or with X simply reacting
faster to shared news. The name is historical and misleading; treat every
result here as a statement about information flow in prices, not about
mechanism.

Two design choices make it worth running at all.

**Residualise first.** A single factor explains roughly a third of daily
return variance in a broad equity universe. Run Granger on raw returns and
almost everything appears to lead almost everything, because they share
lagged exposure to that factor. The test then rediscovers beta and dresses it
as structure. :func:`remove_factors` strips the leading principal components
first, so what remains is the idiosyncratic part where name-specific
information flow can actually be seen.

**Correct for multiple testing.** A universe of n names gives n(n-1) ordered
pairs — nearly 7,000 at n=84. At a nominal 5% level that is ~350 false
positives before any real effect exists. :func:`granger_matrix` applies
Benjamini-Hochberg FDR control across every pair tested.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "LeadLagResult",
    "remove_factors",
    "granger_pair",
    "granger_matrix",
    "benjamini_hochberg",
]


@dataclass(frozen=True)
class LeadLagResult:
    """Outcome of a full pairwise sweep."""

    pvalues: pd.DataFrame          # [source, target]; NaN on the diagonal
    fstats: pd.DataFrame
    significant: pd.DataFrame      # bool, after FDR control
    lags: int
    n_obs: int
    fdr_q: float
    n_tests: int
    n_factors_removed: int

    @property
    def n_significant(self) -> int:
        return int(self.significant.to_numpy().sum())

    @property
    def density(self) -> float:
        """Share of ordered pairs that survive FDR control."""
        return self.n_significant / self.n_tests if self.n_tests else 0.0

    def out_degree(self) -> pd.Series:
        """How many other names each name leads."""
        return self.significant.sum(axis=1).sort_values(ascending=False)

    def in_degree(self) -> pd.Series:
        """How many other names lead each name."""
        return self.significant.sum(axis=0).sort_values(ascending=False)

    def top_links(self, k: int = 15) -> pd.DataFrame:
        """Strongest surviving links, by F statistic."""
        rows = []
        for src in self.significant.index:
            for tgt in self.significant.columns:
                if self.significant.at[src, tgt]:
                    rows.append((src, tgt, self.fstats.at[src, tgt],
                                 self.pvalues.at[src, tgt]))
        out = pd.DataFrame(rows, columns=["source", "target", "f_stat", "p_value"])
        return out.nlargest(k, "f_stat").reset_index(drop=True)


def remove_factors(returns: pd.DataFrame, n_factors: int = 1) -> pd.DataFrame:
    """Project out the leading principal components of ``returns``.

    Returns are standardised per name, decomposed, and the first
    ``n_factors`` components regressed out. The residual is rescaled to the
    original standard deviation so downstream magnitudes stay interpretable.

    With ``n_factors=0`` the input is returned unchanged, which is useful for
    showing how much of an apparent lead-lag network is really shared factor
    exposure.
    """
    if n_factors == 0:
        return returns.copy()
    clean = returns.dropna()
    if clean.empty:
        raise ValueError("no complete rows in returns")

    mu, sigma = clean.mean(), clean.std()
    z = ((clean - mu) / sigma).to_numpy()
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    scores = u[:, :n_factors] * s[:n_factors]        # T x k

    # Least-squares removal of the factor scores from every column at once.
    coef, *_ = np.linalg.lstsq(scores, z, rcond=None)
    resid = z - scores @ coef
    return pd.DataFrame(resid * sigma.to_numpy(), index=clean.index,
                        columns=clean.columns)


def _lag_matrix(x: np.ndarray, lags: int) -> np.ndarray:
    """Columns x[t-1] ... x[t-lags], aligned to rows t = lags .. T-1."""
    return np.column_stack([x[lags - i - 1 : -i - 1] for i in range(lags)])


def _rss(design: np.ndarray, y: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    return float(resid @ resid)


def granger_pair(
    source: np.ndarray, target: np.ndarray, lags: int = 3
) -> tuple[float, float]:
    """Does the past of ``source`` improve a forecast of ``target``?

    Returns ``(F, p)`` from an F-test of the restricted model (target's own
    lags) against the unrestricted model (plus the source's lags).
    """
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    if len(source) != len(target):
        raise ValueError("series must be the same length")
    if lags < 1:
        raise ValueError("lags must be >= 1")

    y = target[lags:]
    n = len(y)
    own = _lag_matrix(target, lags)
    other = _lag_matrix(source, lags)
    const = np.ones((n, 1))

    restricted = np.hstack([const, own])
    unrestricted = np.hstack([const, own, other])

    df_u = n - unrestricted.shape[1]
    if df_u <= 0:
        raise ValueError("not enough observations for this lag order")

    rss_r = _rss(restricted, y)
    rss_u = _rss(unrestricted, y)
    if rss_u <= 0:
        return float("inf"), 0.0

    f = ((rss_r - rss_u) / lags) / (rss_u / df_u)
    f = max(f, 0.0)
    return float(f), float(stats.f.sf(f, lags, df_u))


def benjamini_hochberg(pvalues: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Boolean mask of hypotheses rejected at false-discovery rate ``q``."""
    p = np.asarray(pvalues, dtype=float)
    finite = np.isfinite(p)
    out = np.zeros(p.shape, dtype=bool)
    vals = p[finite]
    if vals.size == 0:
        return out

    order = np.argsort(vals)
    ranked = vals[order]
    m = ranked.size
    thresholds = q * np.arange(1, m + 1) / m
    passing = np.nonzero(ranked <= thresholds)[0]
    if passing.size == 0:
        return out

    cutoff = ranked[passing[-1]]
    flat = out[finite]
    flat[vals <= cutoff] = True
    out[finite] = flat
    return out


def granger_matrix(
    returns: pd.DataFrame,
    lags: int = 3,
    n_factors: int = 1,
    fdr_q: float = 0.05,
    tickers: Optional[Sequence[str]] = None,
) -> LeadLagResult:
    """Run Granger tests over every ordered pair.

    ``pvalues.at[source, target]`` is the test that ``source`` leads
    ``target``. The matrix is asymmetric by construction — that direction is
    the only thing distinguishing this from a correlation matrix.
    """
    data = returns if tickers is None else returns.loc[:, list(tickers)]
    resid = remove_factors(data, n_factors=n_factors)
    names = list(resid.columns)
    arr = resid.to_numpy()
    k = len(names)

    f_mat = np.full((k, k), np.nan)
    p_mat = np.full((k, k), np.nan)
    for j in range(k):           # target
        for i in range(k):       # source
            if i == j:
                continue
            f_mat[i, j], p_mat[i, j] = granger_pair(arr[:, i], arr[:, j], lags)

    mask = benjamini_hochberg(p_mat, q=fdr_q)
    n_tests = int(np.isfinite(p_mat).sum())

    frame = lambda m, dtype=float: pd.DataFrame(  # noqa: E731
        m.astype(dtype), index=names, columns=names
    )
    return LeadLagResult(
        pvalues=frame(p_mat),
        fstats=frame(f_mat),
        significant=frame(mask, bool),
        lags=lags,
        n_obs=len(resid),
        fdr_q=fdr_q,
        n_tests=n_tests,
        n_factors_removed=n_factors,
    )
