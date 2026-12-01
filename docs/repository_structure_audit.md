# Repository structure audit against the team guide

Reference: *Grokked Surrogates: Complete Team Research Guide*, Section 5, pages 13–14.

## Result

The repository now contains every top-level folder and every named source-file slot shown in the guide's repository tree. `src/` and each source subpackage contain `__init__.py`. The eight guide-listed notebooks exist as thin `.ipynb` launchers; implementation logic remains in `src/`.

## Ownership boundaries

- Person C implementation is present in `src/data/`, `src/infra/` (seeds, store, config, manifest), and `src/eval/`.
- `src/infra/jobs.py` is a Person B-owned placeholder.
- `src/train/` modules are Person A-owned placeholders.
- `src/sr/` modules are Person B-owned placeholders. These are deliberately marked pending and are not represented as completed implementations.

## Remaining strict-compliance item

`requirements.lock` is present as an explicit placeholder only. It is **not** a real lockfile. The guide requires `pip freeze` from the team's first working install; generate it in the agreed Colab/Kaggle environment and replace the placeholder before the pilot. Do not treat the placeholder as satisfying reproducible dependency pinning.

## Other research readiness gates (not folder-structure failures)

- Verify all 29 selected official SRSD training files in an internet-enabled environment.
- Complete A/B modules and end-to-end interruption/resume checks.
- Obtain all three approvals on preregistration v0 before the development pilot; freeze v1 before any test-equation SR run.
- Test the private store with team credentials and conduct an independent leakage audit before `ANALYSIS_FREEZE=1`.
