# SRSD-Feynman source provenance and verification

## Primary source

- Repository: https://github.com/omron-sinicx/srsd-benchmark
- Pinned Git revision: `7d00b45d56250717ac08a256dc9f79b836d61027`
- Source code: `datasets/feynman.py`
- Tier lists: `configs/datasets/feynman/easy_set.yaml`, `medium_set.yaml`, `hard_set.yaml`
- User-supplied archive SHA-256: `2da144ba0b78f08977095da80e234194f4160ed1cddbda0ebfbabbdc5222e024`
- Dataset card/license: Hugging Face SRSD-Feynman releases, CC-BY-4.0.
- Pinned dataset file revisions: Easy `a14adbc`, Medium `f4646da`, Hard `69e2bb2` (recorded per equation in the registry).

## Extraction and eligibility

- The three official tier configs contain 120 configured equation IDs.
- 118 classes were parsed from the supplied source; 107 met the project's 2–5 input rule and are stored in `prereg/srsd_equations_verified.json`.
- Each extracted SymPy expression was compared with the source class's independent NumPy `eq_func` over 512 points. 101 of 107 passed. The six source-code parity mismatches are excluded from eligibility: `FeynmanICh34Eq14`, `FeynmanIICh24Eq17`, `FeynmanIIICh9Eq52`, `FeynmanBonus4`, `FeynmanBonus7`, and `FeynmanBonus13`. They are not silently corrected.
- Eligibility requires 2–5 inputs, SymPy preorder node count <= 25, a non-empty 50%-beyond-box shell, <=1% invalid-domain rejection in the shell probe, and successful source `eq_func` parity. Equivalent symbolic targets are deduplicated within each tier. The resulting pool has 96 eligible equation IDs: Easy 23, Medium 36, Hard 37.
- A seeded, outcome-blind draw selected 5 development equations and 24 locked test equations. Seed: `20261129`. Selection JSON SHA-256: `86d8d9dec89e95df82dd209a10bbc2d81f181ed63397a0c2e018ff390da8a42f`. The exact list is in `prereg/equations.txt`.

## Sampling interpretation

- `lo` and `hi` preserve the source sampling ranges/magnitudes.
- `distribution` preserves the source sampling family and sign behavior (`log`, `log_signed`, `log_negative`, `uniform`, `uniform_signed`, `simple_signed`, `uniform_negative`, and integer variants).
- `valid_lo`/`valid_hi` encode operational numerical domains. Positive log/integer variables are clipped to their positive domain; unconstrained signed variables use finite sentinels. These sentinels are computational bounds, not physical limits claimed by the benchmark authors.
- The project regenerates data from source distributions; the benchmark README notes regenerated datasets are resampled and need not exactly match published samples.

## Verification status

- Source-expression parity: 101/107 parsed registry equations passed. All selected 29 passed.
- Protocol preflight: 290/290 selected-equation/replicate checks passed at N=1024 over 10 replicates, including train, selection, monitoring and extrapolation-shell sampling. The locked clean test split was not created by this preflight.
- Official published-sample spot check: `FeynmanIICh34Eq11`, first row of the official Easy training file, matches exactly (absolute error 0). The raw file is pinned to file commit `25c8198`; see `prereg/official_sample_spotcheck.json`.
- Full published-file validation for all 29 equations is still pending an internet-enabled run of `python -m prereg.verify_hf_samples`; this runtime could not download the complete files. Do not describe that full check as complete until the report shows 29/29.

The Hugging Face dataset cards identify the official files as whitespace-delimited train/val/test text files and ground-truth SymPy equations, and state CC-BY-4.0 licensing.
