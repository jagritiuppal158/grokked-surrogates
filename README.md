# Grokked Surrogates

Research code for studying whether grokking checkpoints produce surrogate datasets that improve symbolic equation recovery. The project is split into data, infrastructure, training, symbolic-regression and evaluation stages.

## Current repository state

- `src/data/` contains the original toy equation registry and generic deterministic generator.
- `src/data/research_protocol.py` implements the guide's five-way data protocol for a verified equation specification.
- `src/data/srsd_registry.py` validates provenance-backed SRSD equation metadata.
- `prereg/draw_equations.py` performs the outcome-blind tier-stratified draw.
- `src/infra/` contains deterministic seeds, YAML config loading, a job manifest and a lazy Hugging Face store interface.
- `src/eval/` contains symbolic/predictive metrics, paired statistics, failure accounting and freeze-gated final evaluation.

**Scientific status:** the user-supplied SRSD-Feynman source archive has been integrated. The repository now contains a source-backed registry, an outcome-blind 5-development/24-test selection, a protocol preflight report and a draft v0. All selected equations passed source-function parity and the 290/290 domain preflight. One official published sample row is spot-checked; full published-file verification for all 29 equations remains pending an internet-enabled run. The selection and Person C pipeline are prepared, but v0 still needs team approval and the pilot is not yet authorised.

## Setup

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

After confirming the environment, create the real environment lockfile:

```bash
python -m pip freeze > requirements.lock
```

Commit the lockfile only after reviewing it from the working environment used for experiments.

## Toy data smoke test

The legacy toy pipeline remains available:

```bash
python -m src.data.run_generation
```

It creates generic synthetic data only. It is not the SRSD-Feynman research dataset.

## SRSD equation registry and selection

The source-backed benchmark files are now committed:

- `prereg/srsd_equations_verified.json`: 107 equations with 2–5 inputs, extracted from pinned source revision `7d00b45d56250717ac08a256dc9f79b836d61027`.
- `prereg/eligible_srsd_equations.csv`: 96 eligible, unique equations (Easy 23, Medium 36, Hard 37).
- `prereg/equation_selection.json`: seeded 5-dev/24-test draw (seed `20261129`) and SHA-256.
- `prereg/equations.txt` and `prereg/selected_equation_table.csv`: human-readable list and equation metadata.
- `references/SRSD_SOURCE_PROVENANCE.md`: source version, license, extraction rules, parity exclusions and verification status.

Rebuild the eligibility list and selection with:

```bash
python -m prereg.export_eligible prereg/srsd_equations_verified.json --out prereg/eligible_srsd_equations.csv
python -m prereg.draw_equations prereg/eligible_srsd_equations.csv --seed 20261129 --out prereg/equation_selection.json
```

The six source classes whose independent NumPy implementation disagreed with their SymPy expression are explicitly excluded; they are not silently repaired. The selected 29 equations are outcome-blind and must not be replaced after results are seen.

### Source and protocol checks

```bash
# Compares registry SymPy expressions to the source classes' NumPy eq_func implementations.
python -m prereg.verify_source_archive /path/to/srsd-source.zip

# Download each selected official train file and compare every row (requires internet).
python -m prereg.verify_hf_samples

# Domain-only preflight; does not create locked clean test arrays.
python -m prereg.preflight_protocol --N 1024 --replicates 10
```

The official published-file check is still pending for 28 of the 29 selected equations. Do not mark the full check complete until `official_sample_verification.json` reports 29/29.

## Store configuration

Set secrets outside the repository:

```bash
# Example environment variables; never put real tokens in a file committed to Git.
export HF_TOKEN="..."
export GROK_HF_REPO="your-account/grok-store"
```

The store module uses Hugging Face only when upload/download functions are called. For local testing, no token or network access is required.

## Reproducibility and governance

- Use `src.infra.seeds.seed_from` for deterministic labelled seeds.
- Record code commit, config hashes, environment versions and job IDs with each result.
- Use `docs/decision_log.md` for shared decisions and three-person approvals.
- `prereg/prereg_v0.md` contains the proposed guide-aligned design; obtain all three approvals and time-stamp it before the pilot. v1 must be frozen before any test-equation SR run.
- Keep datasets, model weights, raw PySR outputs and credentials out of Git; store large artefacts in the private data store.
- Every planned job belongs in the manifest/failure ledger, including failures.

## Scope boundary

This repository provides scaffolding and tested utilities, not completed experiment results. Training and PySR execution modules remain owned by Persons A and B. Do not report hypotheses as supported until the pre-registered pipeline has been run and independently reviewed.
