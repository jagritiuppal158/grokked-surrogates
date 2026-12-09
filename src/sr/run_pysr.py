"""Reproducible PySR runner for Person B's symbolic-regression pipeline."""
from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
import subprocess
import sys
from typing import Any, Mapping, Sequence

import numpy as np


def settings_hash(cfg: Mapping[str, Any]) -> str:
    """Return a stable short SHA-256 digest for the complete SR configuration."""
    payload = json.dumps(dict(cfg), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def env_info() -> dict[str, Any]:
    """Capture software and repository identity without initializing Julia again."""
    def package_version(name: str):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        commit = None

    return {
        "python": sys.version.split()[0],
        "numpy": package_version("numpy"),
        "pysr": package_version("pysr"),
        "sympy": package_version("sympy"),
        "commit": commit,
    }


def validate_xy(X, y):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f"X must be a non-empty 2D array; got {X.shape}")
    if y.shape != (X.shape[0],):
        raise ValueError(f"y must have shape ({X.shape[0]},); got {y.shape}")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("PySR input contains NaN or Inf")
    return X, y


def run_pysr(X, y, seed: int, cfg: Mapping[str, Any], names: Sequence[str]):
    """Fit a deterministic, serial PySR search using the same config in every condition."""
    X, y = validate_xy(X, y)
    names = list(names)
    if len(names) != X.shape[1]:
        raise ValueError(f"Expected {X.shape[1]} variable names, received {len(names)}")

    required = ("niterations", "populations", "population_size", "maxsize",
                "parsimony", "binary_ops", "unary_ops", "timeout")
    missing = [key for key in required if key not in cfg]
    if missing:
        raise KeyError(f"Missing PySR configuration keys: {missing}")

    # Import lazily so utilities/tests can import this module without booting Julia.
    from pysr import PySRRegressor

    kwargs = {
        "niterations": int(cfg["niterations"]),
        "populations": int(cfg["populations"]),
        "population_size": int(cfg["population_size"]),
        "maxsize": int(cfg["maxsize"]),
        "parsimony": float(cfg["parsimony"]),
        "binary_operators": list(cfg["binary_ops"]),
        "unary_operators": list(cfg["unary_ops"]),
        "elementwise_loss": str(cfg.get("loss", "loss(x, y) = (x - y)^2")),
        "variable_names": names,
        "random_state": int(seed),
        "deterministic": True,
        "parallelism": "serial",
        "timeout_in_seconds": float(cfg["timeout"]),
        "precision": int(cfg.get("precision", 64)),
        "verbosity": int(cfg.get("verbosity", 0)),
        "progress": bool(cfg.get("progress", False)),
        "temp_equation_file": bool(cfg.get("temp_equation_file", False)),
    }
    if cfg.get("constraints") is not None:
        kwargs["constraints"] = cfg["constraints"]
    if cfg.get("maxdepth") is not None:
        kwargs["maxdepth"] = int(cfg["maxdepth"])

    # The research rule requires the same deterministic serial settings for all jobs.
    model = PySRRegressor(**kwargs)
    model.fit(X, y)
    return model
