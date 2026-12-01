# Pre-registration v0 — Person C proposal, pending team sign-off

**Status:** Prepared with source-backed equations and the guide's fixed design choices. It is **not frozen** until Persons A, B and C approve the decision log and the file is time-stamped/tagged before the pilot.

## Research scope and benchmark

- Primary benchmark: SRSD-Feynman, with Easy / Medium / Hard tiers.
- Source repository: `https://github.com/omron-sinicx/srsd-benchmark`, pinned to `7d00b45d56250717ac08a256dc9f79b836d61027`.
- The source archive hash and dataset revisions are recorded in `references/SRSD_SOURCE_PROVENANCE.md` and the equation registry.
- The six synthetic equations remain a separate sanity/H1c set. They do not replace SRSD-Feynman.

## Equation eligibility and selection

Eligibility is outcome-blind and based on equation properties only:

1. 2–5 inputs.
2. SymPy preorder tree-node count no greater than PySR `maxsize=25`.
3. A non-empty extrapolation shell 50% beyond the source sampling box, clipped to the recorded operational valid domain.
4. At most 1% invalid/non-finite rejection in the shell feasibility probe.
5. Source class NumPy `eq_func` agrees with the extracted SymPy equation on 512 source-distribution points.
6. Equivalent symbolic targets are deduplicated within each tier.

The registry contains 107 source-backed equations meeting the 2–5 input rule. 101/107 passed source `eq_func` parity; six mismatches are explicitly excluded rather than corrected. The eligible pool after shell checks and within-tier deduplication is Easy 23, Medium 36, Hard 37.

A seeded, tier-stratified draw selected:
- Development: 2 Easy, 2 Medium, 1 Hard.
- Locked test: 8 Easy, 10 Medium, 6 Hard.
- Seed: `20261129`.
- Selection content SHA-256: `86d8d9dec89e95df82dd209a10bbc2d81f181ed63397a0c2e018ff390da8a42f`.
- Registry file SHA-256: `f90b6c83440a87cf08c21c1794f9c47e246b5c2063395e264db20796fcb31b00`.
- Selection JSON file SHA-256: `52ab31fd51fab6d6d7dccf2c38e746831439113c1a9d11435133055981abcf9c`.
- Human-readable list: `prereg/equations.txt` (file SHA-256 `12e063994025150faa3a1011d79f02ab61572255db5b70c06c6161db907bbb75`).
- Full metadata: `prereg/selected_equation_table.csv`.

No equation may be replaced after seeing any model, pilot or test outcome. Technical failures are recorded as missing/failed, not swapped.

## Data protocol

- Main N grid: `{64, 256, 1024}`; pilot additionally tests `N=32`.
- Pilot: 180 equation/configuration cells = 5 development equations × α `{1,3,10}` × weight decay `{1e-4,1e-3,1e-2,1e-1}` × N `{32,64,256}`; run 3 replicates per cell (540 runs total), 200,000 steps per run.
- Main replicates: 10 (replicate IDs 0–9).
- Training architecture candidate: MLP width 128, depth 3; tanh or SiLU selected globally by pilot. Learning rate candidates `{3e-4,1e-3,3e-3}` selected on the toy smoke test before the pilot.
- Main training cap: 1,000,000 steps; runs still transitioning may extend only to this preregistered cap.
- Noise η: `{0,0.01,0.05}`; add η × standard deviation of clean training targets × standard normal noise to train and selection only. Monitoring remains clean.
- Train N; selection `max(16, floor(N/4))`; clean monitoring 5,000; clean locked test 5,000; clean locked extrapolation shell 2,000.
- Input sampling preserves the SRSD source distribution, ranges and sign behavior. Invalid-sample rejection limit: 1%.
- Extrapolation shell: 50% beyond each edge of the sampling box, with no shell point inside the interpolation box.
- Standardise inputs and targets using training-set statistics only. PySR receives raw units.
- Data and initialization seeds derive deterministically from equation, N, noise, replicate and split label; SR seed is separate and shared across paired conditions.
- **Locked test and extrapolation arrays are not persisted or materialised before `ANALYSIS_FREEZE=1`.** They are regenerated deterministically only by the final-evaluation path after the freeze.

## Conditions and primary outcomes

- P0: plain symbolic regression on real training data.
- P1*: oracle symbolic regression on M samples from the true equation; same query inputs and PySR settings as surrogate pipelines.
- C_es: early-stopped surrogate (lowest selection-set loss).
- C_pre: mid-plateau surrogate, defined by the log midpoint of `t_fit` and `t_gen`, only when grokking occurs.
- C_grok: first checkpoint at or after `t_gen`.
- C_post: checkpoint at `min(10 × t_gen, end of training)`.
- C_ctrl: validation-loss-matched control, with α=1 and other settings unchanged; match on log10 monitoring NMSE within ±0.3; flag matches with gap >0.1 as weak matches. Sensitivity windows are ±0.05, ±0.1 and ±0.2, as specified in the guide.
- Primary outcome: structural symbolic recovery on clean monitoring outputs, binary and averaged per equation. Exact recovery is secondary.
- Primary hypotheses: H1a compares C_post vs C_es; H1b compares C_grok vs C_ctrl. The oracle gap is descriptive.
- Primary family: two tests, Holm correction, family α=0.05.

## Statistical analysis and decision rules

- Unit of primary inference: equation. Pair conditions within replicate, average replicate differences within equation, then analyse equation-level differences.
- Primary test: Wilcoxon signed-rank, `zero_method="zsplit"`.
- Primary interval: two-level bootstrap (equations, then replicates), 10,000 resamples; report 95% CI and 90% equivalence CI.
- SESOI: 0.10 absolute recovery-rate difference (10 percentage points).
- Supported: 95% CI above zero, estimate at least SESOI, and Holm-adjusted p below 0.05.
- Equivalence: 90% CI entirely inside ±SESOI.
- Negative: 95% CI entirely below zero. Otherwise inconclusive.
- Report matched-pairs rank-biserial effect, fraction of equations improved/unchanged/worsened, power simulation, and full failure denominators.
- SR timeout, crash, non-finite predictions and non-recovery count as recovery=0. Missing checkpoints are treated according to the guide's conditional primary analysis plus all-runs sensitivity analysis. Oracle failure on >80% of runs is excluded from primary analysis only under the pre-registered rule and is shown separately.

## Decisions intentionally deferred to v1

- Query budget M: chosen once using the oracle on development equations only, then frozen for every condition. No test equation may influence M.
- Final PySR hyperparameters, operator set, ε, and timeouts: Person B must validate on development equations and freeze before any test-equation SR run.
- Global network activation, learning rate, weight decay and α: selected by the preregistered pilot/go rule; no per-equation retuning.
- v1 must include pilot results and the dated decision log before the first test-equation SR run.

## Validation status at drafting

- Source expression parity: 101/107 passed; all selected 29 passed.
- Protocol preflight: 290/290 selected-equation × replicate checks passed at N=1024 across 10 replicates for train, selection, monitoring and extrapolation sampling; locked test was not created.
- One published SRSD training-row spot check (`FeynmanIICh34Eq11`) matches exactly. Full published sample-file validation for all 29 equations remains pending an internet-enabled run of `python -m prereg.verify_hf_samples`.

## Freeze and access control

- This v0 must be approved and time-stamped before the pilot (for example, signed git tag or OSF registration).
- v1 must be committed before any test-equation SR run.
- `ANALYSIS_FREEZE=1` is reserved for the tagged final-evaluation workflow, after all analysis code and configs are frozen.
- Any later change requires a dated deviation entry and all-team sign-off.
