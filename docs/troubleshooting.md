# Troubleshooting

## Import errors
Run commands from the repository root. Use `python -m pytest`; package `__init__.py` files are included.

## Missing PyYAML / scientific packages
Install `requirements.txt`. Generate `requirements.lock` from the actual first working environment with `python -m pip freeze > requirements.lock`; do not invent a lockfile from an untested machine.

## Hugging Face store
Set `HF_TOKEN` and `GROK_HF_REPO=owner/repo` as environment secrets. Never commit credentials. `src.infra.store` imports the Hugging Face client lazily, so local tests do not require network access.

## Research registry unavailable
The primary benchmark pipeline intentionally fails closed until a provenance-backed SRSD registry is populated. Do not mark toy equations as SRSD entries.

## Extrapolation shell rejection
Inspect the equation's valid domain, bounds and distribution. Do not loosen the rejection limit or modify ranges after seeing outcomes; document and approve any pre-pilot change.

## Analysis freeze
Set `ANALYSIS_FREEZE=1` only in the frozen final-evaluation workflow after the analysis plan and code commit are locked.
