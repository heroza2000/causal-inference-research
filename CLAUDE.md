# Working rules for this repository

Read this before changing anything. It exists so an agent (or a future me)
does not have to rediscover the constraints by breaking them.

## What this project is

A causal inference research toolkit. The deliverable is *defensible effect
estimates*, not predictions. That distinction drives everything below: a
number here may end up in a research note or in front of someone making a
capital decision, so it has to come with an interval and a method you can
describe out loud.

## The rule that matters most

**Every estimator must be run against a known truth before it is believed.**
`src/causal/simulate.py` generates data whose true effect is set by
construction. If a new estimator cannot recover a known ATE inside tolerance
on those designs, it is wrong — not "differently calibrated".

This is not a style preference. It is the only mechanism in the repo that can
tell a working estimator from a plausible one.

## Non-negotiables

1. **No full-sample statistics in a feature.** No scaler fitted on all rows,
   no z-score against the global mean, no percentile rank over the whole
   series. Fit on past data only. `check_no_lookahead` catches these; run it.

2. **Targets are constructed, never assembled by hand.** Use
   `causal.align.make_supervised`, which shifts the target backwards so it is
   always strictly ahead of the features. Do not build a label column by hand
   and hope the alignment is right.

3. **Never predict on the training matrix.** `model.fit(X, y)` followed by
   `model.predict(X)[-1]` returns a memorised value, not a forecast. Use
   held-out rows or cross-fitting. `aipw` shows the pattern.

4. **No bare floats out of an estimator.** Return an `EffectEstimate` with a
   standard error. A point estimate with no interval will eventually be
   treated as certain by someone downstream.

5. **Seeds are explicit and local.** `np.random.default_rng(seed)` passed in
   as an argument. No `np.random.seed()`, no module-level global state.

6. **A placeholder returns an error, never a neutral value.** If a component
   is not implemented, raise `NotImplementedError`. A constant folded into a
   weighted average contributes no information while consuming weight, and
   nothing downstream can detect it — the output looks like a real estimate.

7. **Fail loudly.** No bare `except:`. No swallowing a `KeyError` and
   returning 0.5. If a schema does not match, that is the bug, and it should
   stop the run.

## Layout

```
src/causal/
  simulate.py   data generators with known ground-truth effects
  estimate.py   estimators returning EffectEstimate
  diagnose.py   checks that can fail: lookahead, balance, overlap
  align.py      supervised alignment (target strictly in the future)
tests/          the recovery suite; see below
notebooks/      exploration only, never an import target
data/           gitignored; raw/ is read-only once written
```

Nothing in `notebooks/` is ever imported by `src/`. Exploration flows one way.

## Running things

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows / Positron terminal
pip install -e ".[dev,research]"
pytest                          # must be green before any commit
ruff check src tests
```

The full suite runs in a couple of seconds and needs no network and no GPU.
That is deliberate: a test suite you can run on every edit is one you will
actually run.

## For agents working in this repo

- Run `pytest` before and after your change. "It imports" is not evidence.
- A change to an estimator requires a recovery test against a known truth in
  the same commit. If you cannot write that test, say so rather than guessing
  at a tolerance.
- Do not relax a tolerance to make a test pass. Tolerances in
  `tests/conftest.py` were sized from measured sampling error across fixed
  seeds; widening one hides a regression. If a tolerance genuinely needs to
  move, say why and show the measurement.
- Do not add a dependency to make one function shorter.
- Do not write into `data/raw/`. Treat it as read-only.
- Never commit anything matching the secrets block in `.gitignore`.
- Keep commits scoped to one change, so a bad one can be reverted alone.

## Known open questions

Honest statement of what has not been settled yet, so nobody assumes it has:

- Treatment effects are constant and additive in every current design.
  Heterogeneous effects, and estimators that target a CATE rather than an
  ATE, are not covered.
- The `ipw` standard error treats the fitted propensity as fixed and is
  therefore optimistic. `aipw` is the one to quote.
- No sensitivity analysis yet for unmeasured confounding (E-values, Rosenbaum
  bounds). Until that exists, a backdoor estimate here rests on an
  untested assumption.
- No panel or difference-in-differences designs, and no clustered standard
  errors. Do not apply these estimators to repeated observations of the same
  unit without adding a clustered variance estimator first.
