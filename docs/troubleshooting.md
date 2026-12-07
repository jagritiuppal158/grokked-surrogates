# PySR / Julia troubleshooting notes (Person B)

## Colab cannot import `src`

The repository root must be on Python's import path after every Colab runtime reset:

```python
import os, sys
from pathlib import Path
REPO_DIR = Path('/content/repo').resolve()
os.chdir(REPO_DIR)
sys.path.insert(0, str(REPO_DIR))
```

## PySR / Julia first import is slow

The first `from pysr import PySRRegressor` may install/precompile Julia dependencies.
Record the elapsed time and preserve the Julia depot/cache as described in the team guide.
Do not interpret first-import time as a typical per-job SR runtime.

## Determinism and parallelism

Production jobs must use `parallelism='serial'`, `deterministic=True`, and a replicate-shared
random seed. Parallelize independent jobs with separate worker processes, after checking
available memory. Do not use multithreading inside an individual research job.

## Numeric scale

The selected SRSD equations contain physical quantities with very small and very large
magnitudes. The provisional configuration uses PySR `precision: 64`; confirm that this is
supported by the installed PySR version before freezing the configuration. Inputs and
outputs supplied to PySR remain in raw units as specified by the research protocol.

## Timeout

The 600-second value in the provisional config is only a starting point. After timing the
five development equations, set timeout to approximately three times their median SR
runtime and record the decision/date before freezing.

## Store not configured

The job runner can write local results, but unattended/resumable jobs require the private
Hugging Face dataset store. Set `HF_TOKEN` and `GROK_HF_REPO` through Colab Secrets or
process environment; never hard-code tokens in notebooks or commit them.

## Surrogate file missing

Checkpoint conditions require Person A's `.npz` artifacts with `X` and `y` arrays. Confirm
the final filename convention, shared query-input hash, and array schema with Person A
before running C_es/C_pre/C_grok/C_post/C_ctrl.
