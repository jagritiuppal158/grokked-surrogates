# Symbolic Regression Baselines and Controls

**Owners:** Person B (SR conditions and budget) with Person C (data and review)
**Status:** Draft. Freeze in pre-registration v0 only after review/sign-off.

## Purpose

All conditions use the same PySR implementation and global search configuration. The
experimental difference is the source of the SR fitting observations. Formula selection
uses the same real held-out selection split in every condition. Monitoring data are used
for clean recovery verification, not formula selection. Test and extrapolation splits remain
locked until the analysis freeze.

## Conditions

| Condition | Data source supplied to PySR | Definition |
|---|---|---|
| P0 | Raw observations | The N real training observations only: `X_train`, `y_train`. No selection, monitoring, test, or extrapolation rows enter `fit`. |
| ORACLE / P1* | True equation at shared query inputs | Evaluate the registered true equation at the replicate's shared query array `X_query`; use the resulting M true-function samples. |
| C_es | Early-stopped checkpoint surrogate | Person A's surrogate generated from the checkpoint with the lowest selection-set loss. |
| C_pre | Mid-plateau checkpoint surrogate | Log-midpoint of `t_fit` and `t_gen`; exists only for runs classified as grokking. |
| C_grok | First post-transition checkpoint | First saved checkpoint at or after `t_gen`. |
| C_post | Later post-grokking checkpoint | Checkpoint at `min(10 * t_gen, end_of_training)`. |
| C_ctrl | Loss-matched control surrogate | Non-grokking control with initialization scale `alpha=1`; other training settings unchanged; match on log10 monitoring NMSE within +/-0.1; a fallback match within +/-0.3 is flagged, not silently treated as an ordinary match. |

`ORACLE` and `P1*` are two labels for the same condition, not two separate jobs.

## Job configuration and pairing

A condition is a job configuration, not a separate implementation. Every job records:

- condition, SRSD equation ID, `N`, noise level, replicate, and data source;
- query budget `M` when the condition uses query points;
- the data/query seed and the PySR seed;
- the PySR configuration hash and software/git environment;
- runtime, status, selected formula, complete Hall of Fame summary, and recovery outcome.

The PySR seed is derived once from `(equation, N, noise, replicate, "pysr")` and shared across all conditions within that replicate. Query inputs are independently generated from the same deterministic `(equation, N, noise, replicate, "query")` seed and shared by ORACLE and every checkpoint condition. The same selection split and evaluation inputs are used across conditions.

## Search budget

**Primary comparison: equal PySR settings.** Every condition uses the same `niterations`, `populations`, `population_size`, `maxsize`, `constraints`, `parsimony`, loss, operator set, precision, and timeout. The nominal search budget is therefore identical in iterations and populations.

Report wall-clock SR time separately from network training time. Equal search settings do not imply equal wall-clock cost: P0 fits N points while surrogate/ORACLE conditions fit M points.

**Sensitivity analysis:** on a pre-specified subset, give P0 the total compute budget of the best surrogate pipeline (network training plus SR) to assess whether extra compute alone accounts for a difference.

## Data isolation

- **P0:** `fit` receives exactly `X_train`, `y_train` from `make_replicate`.
- **ORACLE/P1*:** `fit` receives exactly `X_query` and `true_function(X_query)`. It must not receive checkpoint predictions.
- **Checkpoint conditions:** `fit` receives `X` and `y` from the matching Person A surrogate artifact. Artifacts must identify the same query inputs and replicate.
- **All conditions:** the real `X_sel`, `y_sel` are used only by the formula-selection function. Clean `X_mon`, `yc_mon` are used for recovery checking. Test/extrapolation data are not opened before analysis freeze.

## Formula selection (pre-registered)

Evaluate every retained Hall-of-Fame candidate on the selection set and compute
`NMSE = mean((prediction - y_sel)^2) / var(y_sel)`. Let `L*` be the minimum finite
selection NMSE. Keep candidates with loss at most `max((1 + epsilon) * L*, floor)`,
using `epsilon=0.05` and the configured small-loss floor. Select the candidate with the
lowest expression complexity; break ties by lower selection NMSE and then stable row
index. Preserve the full Hall of Fame. Do not use PySR's built-in `best` choice as the
study's selected formula.

## Recovery and failures

Structural recovery on clean true-equation monitoring outputs is primary. Exact recovery
of printed constants is secondary for noise-free conditions. A failed recovery is recorded
as `0`. A timeout or SR crash is retained in failure accounting and is never silently
removed. If a timeout returns a partial Hall of Fame, preserve it, but mark the job status as
timeout and primary recovery as zero.

## Required automated checks

1. P0 fitting arrays equal the real `X_train`, `y_train` arrays and contain no selection or monitoring rows.
2. ORACLE fitting inputs equal the shared query array and targets equal the registered true equation evaluated at those exact inputs.
3. Checkpoint conditions load the corresponding surrogate artifact, not raw or oracle data.
4. Every condition uses identical frozen PySR search settings and the replicate-shared PySR seed.
5. Formula selection uses only the selection split.
6. Test and extrapolation arrays remain inaccessible before analysis freeze.

## Freeze procedure

This file is a draft until Persons B and C review it and the team records approval in
`docs/decision_log.md` and pre-registration v0. A frozen PySR configuration must be
hashed and that hash stored with every result. Any later change requires a dated deviation
entry before affected runs are interpreted.
