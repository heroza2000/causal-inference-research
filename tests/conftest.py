import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

# Recovery tolerance for the estimators. Sized from the observed sampling
# error across the 20 fixed seeds used in the coverage tests (max absolute
# error 0.113), and well below the bias of the unadjusted baselines
# (0.59 and above). Tightening this below ~0.15 makes the tests flaky for
# reasons that have nothing to do with correctness.
RECOVERY_TOL = 0.20

# Seeds are fixed, so every statistical assertion in this suite is
# deterministic. A failure means the code changed, not that the dice rolled
# badly.
COVERAGE_SEEDS = tuple(range(20))


@pytest.fixture
def prices() -> pd.DataFrame:
    """A deterministic random-walk price series for leakage tests.

    Indexed by business day on purpose. A real time index is not decoration:
    it makes the "preserve the index" contract enforceable, because a builder
    that quietly calls ``reset_index`` then returns integers that cannot be a
    subset of a ``DatetimeIndex`` and is rejected. With a plain integer index
    the same mistake can slip through unnoticed.
    """
    rng = np.random.default_rng(20261210)
    n = 400
    steps = rng.normal(loc=0.0004, scale=0.012, size=n)
    price = 100.0 * np.exp(np.cumsum(steps))
    return pd.DataFrame(
        {
            "price": price,
            "volume": rng.integers(1_000_000, 5_000_000, size=n).astype(float),
        },
        index=pd.bdate_range("2024-01-01", periods=n, name="date"),
    )
