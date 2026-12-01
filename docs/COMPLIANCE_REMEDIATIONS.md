# Person C compliance corrections applied

This note records corrections to already-implemented Person C work after checking the Team Research Guide.

## Correct interpretation retained

The guide's checkpoint-selection reference (PDF page 41) uses a primary control-matching window of `±0.3` in `log10` monitoring NMSE and flags matches with a gap greater than `0.1` as weak. The preregistration retains those values. The guide's sensitivity windows are `±0.05`, `±0.1`, and `±0.2`; these are now explicitly listed in preregistration v0. The primary threshold was not changed to `±0.1`.

## Code corrections

1. `src/data/generate_research.py` now loads `configs/research_data.yaml` by default. Registry, selection file, expected selection hash, noise levels, monitoring/test/extrapolation sizes, shell fraction, and invalid-sample threshold are read from the YAML configuration rather than duplicated in the CLI implementation.
2. Selection content hash is checked against both the selection JSON and the expected hash in the research YAML before generating any data.
3. `src/eval/metrics.py::exact_recovery` now implements the guide's stricter secondary metric: matching expression-tree operators/symbols plus corresponding printed numeric constants within the configured relative/absolute tolerance (default relative tolerance 1%). This is distinct from mathematical structural equivalence.
4. Extrapolation-shell membership for `uniform_signed` and `simple_signed` distributions is now checked against the absolute-magnitude training interval, so negative samples are not incorrectly classified as outside the box merely because the source interval is stored as positive magnitudes.
5. Regression tests cover the exact-recovery tolerance and signed-distribution extrapolation shell.

## Verification performed

- `PYTHONPATH=. pytest -q`: 112 passed.
- `python -m compileall -q src prereg tests`: passed.
- Research YAML loads successfully.
- Equation-selection content hash matches the configured expected hash.

## Remaining external checks (not represented as completed)

- Full official SRSD sample-file verification for all selected equations still requires the internet-enabled source verification step.
- Team review/sign-off and time-stamping of preregistration v0 remain required before the pilot.
- Actual Hugging Face credentials/store connectivity and the team's pinned runtime lockfile must be validated in the team's environment.
