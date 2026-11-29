"""
Dataset generation pipeline for Grokked Surrogates research.

This module provides functionality for:
- Sampling inputs uniformly within equation-specific domains.
- Evaluating mathematical equations to generate target values.
- Validating generated datasets.
- Saving datasets in compressed NumPy format.
- Creating JSON manifests with reproducibility metadata and SHA-256 hashes.
- Running the complete generation and saving pipeline.

All datasets are generated using explicit random seeds to support
reproducibility of experiments.
"""

import numpy as np
from pathlib import Path
import json
import hashlib

from src.data.equations import get_equation, evaluate_equation


def sample_inputs(equation_id, n_samples, seed):

    if not isinstance(n_samples, int) or isinstance(n_samples, bool):
        raise TypeError("n_samples must be an integer.")

    if n_samples <= 0:
        raise ValueError("n_samples must be greater than zero.")

    equation = get_equation(equation_id)

    rng = np.random.default_rng(seed)

    X = np.column_stack([
        rng.uniform(lower, upper, n_samples)
        for lower, upper in equation.domain
    ])

    return X


def generate_dataset(equation_id, n_samples, seed):

    X = sample_inputs(equation_id, n_samples, seed)

    y = evaluate_equation(equation_id, X)

    return X, y


def validate_dataset(equation_id, X, y):

    equation = get_equation(equation_id)

    X = np.asarray(X)
    y = np.asarray(y)

    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")

    if y.ndim != 1:
        raise ValueError("y must be a 1D array.")

    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must contain the same number of samples.")

    if X.shape[0] == 0:
        raise ValueError("Dataset must not be empty.")

    if X.shape[1] != len(equation.variables):
        raise ValueError("Incorrect input dimensionality.")

    if not np.all(np.isfinite(X)):
        raise ValueError("X contains non-finite values.")

    if not np.all(np.isfinite(y)):
        raise ValueError("y contains non-finite values.")

    for i, (lower, upper) in enumerate(equation.domain):

        if np.any(X[:, i] < lower) or np.any(X[:, i] > upper):
            raise ValueError("X contains values outside the equation domain.")

    return True


def save_dataset(
    equation_id,
    X,
    y,
    seed,
    output_dir: str | Path = "data/generated",
):

    validate_dataset(equation_id, X, y)

    equation = get_equation(equation_id)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    file_path = output_dir / f"{equation_id}_seed{seed}.npz"

    np.savez_compressed(
        file_path,
        X=X,
        y=y,
        equation_id=equation_id,
        expression=equation.expression,
        variables=np.array(equation.variables),
        domain=np.array(equation.domain),
        seed=seed,
    )

    return file_path


def create_manifest(equation_id, X, y, seed, dataset_path):

    validate_dataset(equation_id, X, y)

    equation = get_equation(equation_id)

    dataset_path = Path(dataset_path)

    file_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()

    manifest = {
        "equation_id": equation_id,
        "expression": equation.expression,
        "family": equation.family,
        "difficulty": equation.difficulty,
        "variables": list(equation.variables),
        "domain": [list(bounds) for bounds in equation.domain],
        "n_samples": int(X.shape[0]),
        "input_dimension": int(X.shape[1]),
        "seed": int(seed),
        "dataset_file": dataset_path.name,
        "sha256": file_hash,
    }

    manifest_path = dataset_path.with_suffix(".json")

    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    return manifest_path


def generate_and_save_dataset(
    equation_id,
    n_samples,
    seed,
    output_dir="data/generated",
):

    X, y = generate_dataset(equation_id, n_samples, seed)

    validate_dataset(equation_id, X, y)

    dataset_path = save_dataset(
        equation_id,
        X,
        y,
        seed,
        output_dir,
    )

    manifest_path = create_manifest(
        equation_id,
        X,
        y,
        seed,
        dataset_path,
    )

    return {
        "X": X,
        "y": y,
        "dataset_path": dataset_path,
        "manifest_path": manifest_path,
    }

def generate_from_config(config_path="configs/data.yaml"):

    from src.data.config import load_data_config

    config = load_data_config(config_path)

    dataset_settings = config["dataset"]
    equations = config["equations"]

    output_dir = dataset_settings["output_dir"]
    n_samples = dataset_settings["default_samples"]
    seeds = dataset_settings["seeds"]

    results = []

    for equation_id in equations:

        for seed in seeds:

            result = generate_and_save_dataset(
                equation_id=equation_id,
                n_samples=n_samples,
                seed=seed,
                output_dir=output_dir,
            )

            results.append(result)

    return results