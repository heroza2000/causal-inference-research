"""Granger tests must detect a lead that exists and reject one that doesn't.

The third test is the one that justifies the whole design: two series driven
by a shared autocorrelated factor, with no lead-lag relationship between
them at all, produce a confident spurious result on raw returns. Removing the
factor first removes the illusion.
"""

import numpy as np
import pandas as pd
import pytest

from causal.leadlag import (
    benjamini_hochberg,
    granger_matrix,
    granger_pair,
    remove_factors,
)


def ar1(n, phi=0.5, scale=1.0, rng=None):
    rng = rng or np.random.default_rng(0)
    e = rng.normal(scale=scale, size=n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


# --------------------------------------------------------------------------
# The pairwise test
# --------------------------------------------------------------------------


def test_detects_a_real_lead():
    """Y_t = 0.4 X_{t-1} + noise. X leads Y by construction."""
    rng = np.random.default_rng(1)
    n = 1500
    x = ar1(n, 0.3, rng=rng)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.4 * x[t - 1] + rng.normal(scale=0.5)

    f, p = granger_pair(x, y, lags=3)
    assert p < 1e-6, f"failed to detect a lead that is in the data (p={p:.3g})"
    assert f > 20


def test_direction_is_asymmetric():
    """The reverse direction must not light up. Asymmetry is the whole point."""
    rng = np.random.default_rng(2)
    n = 1500
    x = ar1(n, 0.3, rng=rng)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.4 * x[t - 1] + rng.normal(scale=0.5)

    _, p_forward = granger_pair(x, y, lags=3)
    _, p_reverse = granger_pair(y, x, lags=3)
    assert p_forward < 1e-6
    assert p_reverse > 0.01, f"spurious reverse link (p={p_reverse:.3g})"


def test_independent_series_are_not_linked():
    rng = np.random.default_rng(3)
    n = 1500
    f, p = granger_pair(ar1(n, 0.4, rng=rng), ar1(n, 0.4, rng=rng), lags=3)
    assert p > 0.05, f"found a link between independent series (p={p:.3g})"


def test_a_shared_factor_fabricates_a_link_until_it_is_removed():
    """Why `remove_factors` exists.

    X and Y both load on one autocorrelated factor and have no relationship
    to each other. Because the factor is persistent, X's past predicts Y's
    present, and the raw test reports a strong link in both directions.
    """
    rng = np.random.default_rng(4)
    n = 2000
    factor = ar1(n, 0.6, rng=rng)
    x = factor + rng.normal(scale=0.5, size=n)
    y = factor + rng.normal(scale=0.5, size=n)

    _, p_raw = granger_pair(x, y, lags=3)
    assert p_raw < 0.01, (
        "this fixture is supposed to produce a spurious link on raw series; "
        f"got p={p_raw:.3g}"
    )

    frame = pd.DataFrame({"X": x, "Y": y})
    resid = remove_factors(frame, n_factors=1)
    _, p_clean = granger_pair(resid["X"].to_numpy(), resid["Y"].to_numpy(), lags=3)
    assert p_clean > 0.05, (
        f"factor removal did not clear the spurious link (p={p_clean:.3g})"
    )


def test_mismatched_lengths_rejected():
    with pytest.raises(ValueError, match="same length"):
        granger_pair(np.zeros(10), np.zeros(11))


def test_zero_lags_rejected():
    with pytest.raises(ValueError, match="lags must be"):
        granger_pair(np.zeros(100), np.zeros(100), lags=0)


# --------------------------------------------------------------------------
# Multiple testing
# --------------------------------------------------------------------------


def test_bh_rejects_nothing_when_all_null():
    rng = np.random.default_rng(5)
    p = rng.uniform(size=5000)          # null: p ~ Uniform(0,1)
    rejected = benjamini_hochberg(p, q=0.05)
    assert rejected.sum() <= 5, f"{rejected.sum()} rejections under the null"


def test_bh_finds_planted_signal():
    rng = np.random.default_rng(6)
    p = np.concatenate([rng.uniform(size=4900), np.full(100, 1e-8)])
    rejected = benjamini_hochberg(p, q=0.05)
    assert rejected.sum() >= 100
    assert rejected[-100:].all()


def test_bh_is_less_permissive_than_uncorrected():
    rng = np.random.default_rng(7)
    p = rng.uniform(size=2000)
    assert benjamini_hochberg(p, 0.05).sum() < (p < 0.05).sum()


def test_bh_handles_nan():
    p = np.array([1e-9, np.nan, 0.5])
    out = benjamini_hochberg(p, q=0.05)
    assert out[0] and not out[2] and not out[1]


# --------------------------------------------------------------------------
# The full sweep
# --------------------------------------------------------------------------


@pytest.fixture
def planted_panel():
    """Five names; A leads B by one day. Everything else is noise plus factor."""
    rng = np.random.default_rng(8)
    n = 1200
    factor = ar1(n, 0.5, rng=rng)
    cols = {name: factor + rng.normal(scale=1.0, size=n) for name in "ABCDE"}
    b = cols["B"].copy()
    for t in range(1, n):
        b[t] += 0.5 * cols["A"][t - 1]
    cols["B"] = b
    return pd.DataFrame(cols)


def test_sweep_recovers_the_planted_edge(planted_panel):
    res = granger_matrix(planted_panel, lags=2, n_factors=1, fdr_q=0.05)
    assert res.significant.at["A", "B"], "planted A->B edge not recovered"
    assert not res.significant.at["B", "A"], "reverse edge should not appear"


def test_sweep_shape_and_bookkeeping(planted_panel):
    res = granger_matrix(planted_panel, lags=2, n_factors=1)
    k = planted_panel.shape[1]
    assert res.pvalues.shape == (k, k)
    assert res.n_tests == k * (k - 1)
    assert np.isnan(np.diag(res.pvalues.to_numpy())).all(), "diagonal must be empty"
    assert not res.significant.to_numpy().diagonal().any()
    assert 0.0 <= res.density <= 1.0


def test_degrees_agree_with_the_matrix(planted_panel):
    res = granger_matrix(planted_panel, lags=2, n_factors=1)
    assert res.out_degree().sum() == res.n_significant
    assert res.in_degree().sum() == res.n_significant
    assert res.out_degree().at["A"] >= 1


def test_removing_the_factor_thins_the_network(planted_panel):
    """The headline methodological claim, asserted rather than asserted-at."""
    raw = granger_matrix(planted_panel, lags=2, n_factors=0)
    clean = granger_matrix(planted_panel, lags=2, n_factors=1)
    assert raw.n_significant > clean.n_significant, (
        f"raw {raw.n_significant} vs residualised {clean.n_significant} — "
        "factor removal should remove spurious links"
    )


def test_top_links_are_ordered(planted_panel):
    res = granger_matrix(planted_panel, lags=2, n_factors=1)
    top = res.top_links(5)
    if len(top) > 1:
        assert top["f_stat"].is_monotonic_decreasing
    assert set(top.columns) == {"source", "target", "f_stat", "p_value"}


def test_remove_factors_is_a_no_op_at_zero():
    rng = np.random.default_rng(9)
    frame = pd.DataFrame(rng.normal(size=(200, 4)), columns=list("WXYZ"))
    pd.testing.assert_frame_equal(remove_factors(frame, 0), frame)


def test_remove_factors_strips_the_factor():
    """After removal, the leading component should explain far less."""
    rng = np.random.default_rng(10)
    n = 800
    factor = ar1(n, 0.5, rng=rng)
    frame = pd.DataFrame(
        {c: factor + rng.normal(scale=0.4, size=n) for c in "ABCDEF"}
    )

    def pc1_share(df):
        z = (df - df.mean()) / df.std()
        s = np.linalg.svd(z.to_numpy(), compute_uv=False)
        return s[0] ** 2 / np.sum(s**2)

    assert pc1_share(frame) > 0.7
    assert pc1_share(remove_factors(frame, 1)) < 0.35
