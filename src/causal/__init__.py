"""Causal inference research toolkit.

Four modules, each with one job:

``simulate``
    Data generators whose true effect is known by construction. Estimators can
    be proved wrong here.
``estimate``
    Effect estimators returning typed results with standard errors, including
    a deliberately biased baseline to measure adjustment against.
``diagnose``
    Checks that can fail: temporal lookahead, covariate balance, overlap.
``align``
    Supervised-learning alignment that makes label leakage structurally hard.
``universe``
    The equity symbols this research covers. Imports nothing.
``data``
    Price loading with per-ticker caching and validation on every read.
``features``
    Trailing-only features, proved leak-free by the tests.
``leadlag``
    Granger tests for predictive precedence, with the market factor removed
    first and false discoveries controlled.

The working rule for this project: a number without an interval is not a
result, and an estimator that has never been run against a known truth is not
yet evidence of anything.
"""

from causal.align import make_supervised, verify_alignment
from causal.data import (
    FetchReport,
    PriceDataError,
    fetch_universe,
    load_panel,
    load_prices,
)
from causal.features import FEATURE_COLUMNS, build_features, build_panel_features
from causal.leadlag import (
    LeadLagResult,
    benjamini_hochberg,
    granger_matrix,
    granger_pair,
    remove_factors,
)
from causal.diagnose import (
    LookaheadReport,
    LookaheadViolation,
    check_no_lookahead,
    overlap_summary,
    raise_for_lookahead,
    standardised_differences,
)
from causal.estimate import (
    EffectEstimate,
    aipw,
    diff_in_means,
    ipw,
    iv_2sls,
    ols_adjust,
)
from causal.simulate import (
    SyntheticDataset,
    make_confounded,
    make_iv,
    make_timeseries,
)
from causal.universe import UNIVERSE, single_names

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # simulate
    "SyntheticDataset",
    "make_confounded",
    "make_iv",
    "make_timeseries",
    # estimate
    "EffectEstimate",
    "diff_in_means",
    "ols_adjust",
    "ipw",
    "aipw",
    "iv_2sls",
    # diagnose
    "LookaheadReport",
    "LookaheadViolation",
    "check_no_lookahead",
    "raise_for_lookahead",
    "standardised_differences",
    "overlap_summary",
    # align
    "make_supervised",
    "verify_alignment",
    # universe
    "UNIVERSE",
    "single_names",
    # data
    "FetchReport",
    "PriceDataError",
    "load_prices",
    "fetch_universe",
    "load_panel",
    # features
    "FEATURE_COLUMNS",
    "build_features",
    "build_panel_features",
    # leadlag
    "LeadLagResult",
    "granger_pair",
    "granger_matrix",
    "remove_factors",
    "benjamini_hochberg",
]
