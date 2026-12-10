# Causal Inference Research

Causal inference toolkit — Ozagho Innovations.

The organising idea: **an estimator you have never run against a known truth is
not evidence of anything.** Observational data cannot tell you that your
estimator is wrong. Synthetic data with a known effect can, so that is where
every method here starts.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows / Positron terminal
pip install -e ".[dev,research]"
pytest
```

Forty tests, roughly two seconds, no network and no GPU.

## What it does

```python
from causal import make_confounded, diff_in_means, aipw

data = make_confounded(n=4000, seed=7)   # true ATE is 2.0 by construction

print(diff_in_means(data.y, data.t))
# diff_in_means: 2.7089 (se 0.0804, 95% CI [2.5513, 2.8666], n=4000)

print(aipw(data.y, data.t, data.X, seed=7))
# aipw: 2.0114 (se 0.0391, 95% CI [1.9348, 2.0880], n=4000)
```

The unadjusted estimate is off by 0.71 and its interval excludes the truth.
That gap is the whole point: it is what adjustment is buying, measured rather
than asserted.

## The modules

| Module | Job |
| --- | --- |
| `simulate` | Data generators with a known true effect — backdoor, instrumental-variable, and a lagged-treatment time series |
| `estimate` | `diff_in_means`, `ols_adjust`, `ipw`, `aipw`, `iv_2sls`, all returning an `EffectEstimate` with a standard error |
| `diagnose` | Checks that can fail: temporal lookahead, covariate balance, propensity overlap |
| `align` | `make_supervised`, which makes label leakage structurally hard rather than merely discouraged |
| `universe` | The equity symbols under study. Imports nothing, so it can be reused anywhere |
| `data` | Price loading, per-ticker caching, and schema validation on every read |
| `features` | Trailing-only features, proved leak-free by the tests rather than by inspection |

## Getting real data

```bash
python scripts/fetch_prices.py            # 10y daily bars -> data/raw/prices/
```

Resumable — cached tickers are skipped, so re-running after a dropped
connection picks up where it stopped. Failures are reported per ticker rather
than silently dropped, because a universe that quietly shrinks from 84 names
to 61 changes what a cross-sectional result means.

```python
from causal import load_panel, build_panel_features, single_names

panel = load_panel(single_names())
features = build_panel_features(panel)   # MultiIndex: (ticker, date)
```

Features are ratios and z-scores, never price levels, so they are comparable
across names — a test asserts that multiplying every price by a constant
leaves them unchanged. Nothing is pooled across tickers, since a
cross-sectional transform computed over the whole panel mixes information
across dates, which is lookahead wearing a different hat.

### Designs and what they prove

- **`make_confounded`** — `X` drives both treatment and outcome. A difference
  in means is biased; regression adjustment, weighting, and AIPW all recover
  the effect. The biased baseline is kept deliberately, so the suite can show
  that adjustment does work.
- **`make_iv`** — an unobserved confounder `U` is withheld from the returned
  frame. No amount of adjustment on observed covariates recovers the truth
  (regression is off by ~0.9); only 2SLS using the instrument does.
- **`make_timeseries`** — autocorrelated outcome with a one-period-lagged
  treatment, already aligned to the past.

## Leakage guards

`check_no_lookahead` rebuilds your features on truncated data and compares.
It catches two distinct failure modes:

- **Values that move under truncation** — a scaler fitted on all rows, a
  z-score against the global mean, a rank over the full sample.
- **A final row the builder cannot produce** — a centred rolling window or a
  negative shift. Such a builder never returns a *different* value for a row
  it emits; it simply declines to emit the last ones, and that refusal is the
  tell.

```python
from causal.diagnose import check_no_lookahead

report = check_no_lookahead(my_feature_builder, raw_frame)
assert report, report.summary()
```

`make_supervised` handles the other half — target alignment:

```python
from causal.align import make_supervised, verify_alignment

X, y = make_supervised(frame, ["ma5", "rsi14"], target_col="close", horizon=1)
verify_alignment(frame, X, y, "close", horizon=1)
```

A horizon of 0 raises, and the target column cannot appear among the features.
Both are refused rather than warned about.

## Conventions

Working rules, and the rationale behind each, are in `CLAUDE.md` — including
what is deliberately *not* implemented yet (heterogeneous effects, sensitivity
analysis for unmeasured confounding, panel designs, clustered standard
errors). Read that section before applying any of this to real data.

## Layout

```
src/causal/     library code
tests/          recovery suite, leakage guards, alignment tests
notebooks/      exploration; never imported by src/
data/           gitignored; raw/ is read-only once written
```
