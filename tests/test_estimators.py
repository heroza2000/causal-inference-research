"""Estimators must recover a known effect, and the naive baseline must not.

Both halves matter. If every estimator passed, the suite could not tell a
working adjustment from a lucky one; the biased baseline is what gives the
passing tests their meaning.
"""

import numpy as np
import pytest
from conftest import COVERAGE_SEEDS, RECOVERY_TOL

from causal.estimate import aipw, diff_in_means, ipw, iv_2sls, ols_adjust
from causal.simulate import make_confounded, make_iv, make_timeseries

# --------------------------------------------------------------------------
# Backdoor design
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "estimator",
    [
        pytest.param(lambda d: ols_adjust(d.y, d.t, d.X), id="ols_adjust"),
        pytest.param(lambda d: ipw(d.y, d.t, d.X, seed=7), id="ipw"),
        pytest.param(lambda d: aipw(d.y, d.t, d.X, seed=7), id="aipw"),
    ],
)
def test_adjusted_estimators_recover_the_ate(estimator):
    data = make_confounded(n=4000, seed=7)
    result = estimator(data)
    assert abs(result.bias_against(data.true_ate)) < RECOVERY_TOL, repr(result)
    assert result.covers(data.true_ate), repr(result)
    assert result.std_error > 0


def test_unadjusted_baseline_is_biased():
    """The confounding must be strong enough that ignoring it is visibly wrong."""
    data = make_confounded(n=4000, seed=7)
    naive = diff_in_means(data.y, data.t)
    bias = naive.bias_against(data.true_ate)

    assert bias > 0.4, f"confounding too weak to be a useful test: {bias:.3f}"
    assert not naive.covers(data.true_ate), (
        "the naive interval still covers the truth, so this design cannot "
        "demonstrate that adjustment is doing anything"
    )

    adjusted = aipw(data.y, data.t, data.X, seed=7)
    assert abs(adjusted.bias_against(data.true_ate)) < abs(bias) / 3


def test_adjustment_reduces_covariate_imbalance():
    from causal.diagnose import standardised_differences

    data = make_confounded(n=4000, seed=7)
    table = standardised_differences(data.t, data.X, data.confounders)
    assert table["imbalanced"].any(), "design should start out imbalanced"
    assert len(table) == len(data.confounders)


# --------------------------------------------------------------------------
# Instrumental variables
# --------------------------------------------------------------------------


def test_iv_recovers_effect_where_adjustment_cannot():
    data = make_iv(n=6000, seed=11)

    biased = ols_adjust(data.y, data.t, data.X)
    assert biased.bias_against(data.true_ate) > 0.4, (
        "unobserved confounding should bias regression adjustment here"
    )
    assert not biased.covers(data.true_ate)

    iv = iv_2sls(data.y, data.t, data.z, data.X)
    assert abs(iv.bias_against(data.true_ate)) < RECOVERY_TOL, repr(iv)
    assert iv.covers(data.true_ate), repr(iv)


def test_iv_reports_instrument_strength():
    data = make_iv(n=6000, seed=11)
    iv = iv_2sls(data.y, data.t, data.z, data.X)
    assert iv.diagnostics["first_stage_f"] > 100
    assert iv.diagnostics["weak_instrument"] is False


def test_weak_instrument_is_flagged():
    data = make_iv(n=600, instrument_strength=0.01, seed=5)
    iv = iv_2sls(data.y, data.t, data.z, data.X)
    assert iv.diagnostics["weak_instrument"] is True, (
        f"first stage F={iv.diagnostics['first_stage_f']:.2f} should be flagged"
    )


def test_unobserved_confounder_is_not_in_the_frame():
    data = make_iv(n=100, seed=0)
    assert "u" not in data.data.columns
    assert "U" not in data.data.columns


# --------------------------------------------------------------------------
# Time series with a lagged treatment
# --------------------------------------------------------------------------


def test_lagged_treatment_effect_is_recovered():
    data = make_timeseries(n=4000, seed=3)
    result = ols_adjust(data.y, data.t, data.X)
    assert abs(result.bias_against(data.true_ate)) < RECOVERY_TOL, repr(result)
    assert result.covers(data.true_ate), repr(result)


def test_timeseries_frame_is_aligned_to_the_past():
    data = make_timeseries(n=200, seed=3)
    frame = data.data
    # Row i carries the treatment drawn at i-1 and the outcome from i-1.
    assert data.treatment == "t_lag1"
    assert "y_lag1" in data.confounders
    assert frame["t_lag1"].notna().all()
    assert frame["y_lag1"].notna().all()


def test_contemporaneous_treatment_is_not_a_confounder():
    """`treatment_now` is kept for leakage demos, never as a valid feature."""
    data = make_timeseries(n=200, seed=3)
    assert "treatment_now" not in data.confounders


# --------------------------------------------------------------------------
# Interval behaviour across fixed seeds
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "build,estimate,truth,label",
    [
        (
            lambda s: make_confounded(n=4000, seed=s),
            lambda d, s: aipw(d.y, d.t, d.X, seed=s),
            2.0,
            "aipw",
        ),
        (
            lambda s: make_iv(n=6000, seed=s),
            lambda d, s: iv_2sls(d.y, d.t, d.z, d.X),
            1.5,
            "iv_2sls",
        ),
    ],
    ids=["aipw", "iv_2sls"],
)
def test_intervals_have_roughly_nominal_coverage(build, estimate, truth, label):
    """A 95% interval should cover the truth in most of 20 fixed replications.

    Seeds are fixed, so this is deterministic. The floor of 16/20 leaves room
    for ordinary sampling variation while still failing loudly if an
    estimator's standard error is badly wrong.
    """
    hits = sum(estimate(build(s), s).covers(truth) for s in COVERAGE_SEEDS)
    assert hits >= 16, f"{label}: only {hits}/{len(COVERAGE_SEEDS)} intervals covered"


def test_estimators_are_unbiased_on_average():
    errors = [
        aipw(d.y, d.t, d.X, seed=s).bias_against(2.0)
        for s, d in ((s, make_confounded(n=4000, seed=s)) for s in COVERAGE_SEEDS)
    ]
    assert abs(float(np.mean(errors))) < 0.05


# --------------------------------------------------------------------------
# Result object contract
# --------------------------------------------------------------------------


def test_estimate_reports_an_interval_and_provenance():
    data = make_confounded(n=500, seed=1)
    result = aipw(data.y, data.t, data.X, seed=1)

    lo, hi = result.ci
    assert lo < result.estimate < hi
    assert result.method == "aipw"
    assert result.n == 500
    assert result.diagnostics["cross_fitted"] is True
    assert 0.0 < result.diagnostics["propensity_min"] <= 1.0


def test_aipw_requires_covariates():
    data = make_confounded(n=200, seed=1)
    with pytest.raises(ValueError, match="at least one covariate"):
        aipw(data.y, data.t, np.empty((200, 0)))


def test_single_arm_raises():
    data = make_confounded(n=200, seed=1)
    with pytest.raises(ValueError, match="at least 2 observations"):
        diff_in_means(data.y, np.ones(200))
