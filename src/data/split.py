
"""
Dataset splitting and persistence utilities.

Provides reproducible train/validation/test splitting, validation,
and saving of split datasets with metadata and source hashes.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from src.data.make_data import validate_dataset


def split_dataset(X, y, ratios=(0.70, 0.15, 0.15), seed=42):
    """
    Split a dataset into training, validation, and test subsets.

    Returns a dictionary containing (X_subset, y_subset) tuples.
    """

    X = np.asarray(X)
    y = np.asarray(y)

    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")

    if y.ndim != 1:
        raise ValueError("y must be a 1D array.")

    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must have the same number of samples.")

    if X.shape[0] < 3:
        raise ValueError("At least 3 samples are required.")

    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("X and y must contain only finite values.")

    if len(ratios) != 3:
        raise ValueError("Exactly three split ratios are required.")

    ratios = np.asarray(ratios, dtype=float)

    if not np.all(np.isfinite(ratios)):
        raise ValueError("Split ratios must be finite.")

    if np.any(ratios <= 0):
        raise ValueError("Every split ratio must be positive.")

    if not np.isclose(ratios.sum(), 1.0):
        raise ValueError("Split ratios must sum to 1.")

    n_samples = X.shape[0]

    n_train = int(n_samples * ratios[0])
    n_val = int(n_samples * ratios[1])
    n_test = n_samples - n_train - n_val

    if min(n_train, n_val, n_test) <= 0:
        raise ValueError("Each split must contain at least one sample.")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_samples)

    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]

    return {
        "train": (X[train_indices], y[train_indices]),
        "validation": (X[val_indices], y[val_indices]),
        "test": (X[test_indices], y[test_indices]),
    }


def split_and_save_dataset(
    equation_id,
    seed,
    dataset_dir="data/generated",
    output_dir="data/splits",
    ratios=(0.70, 0.15, 0.15),
):
    """
    Load a generated dataset, split it and save the split data.

    The original generated dataset is not modified.

    Saves:
    - A compressed NPZ file containing split arrays and indices.
    - A JSON manifest containing split metadata and SHA-256 hashes.
    """

    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)

    dataset_path = dataset_dir / f"{equation_id}_seed{seed}.npz"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    with np.load(dataset_path, allow_pickle=False) as data:
        X = data["X"]
        y = data["y"]

        stored_equation_id = str(data["equation_id"].item())
        stored_seed = int(data["seed"].item())
        expression = str(data["expression"].item())
        variables = data["variables"]
        domain = data["domain"]

    if stored_equation_id != equation_id:
        raise ValueError("Dataset equation ID does not match requested ID.")

    if stored_seed != seed:
        raise ValueError("Dataset seed does not match requested seed.")

    validate_dataset(equation_id, X, y)

    splits = split_dataset(X, y, ratios=ratios, seed=seed)

    # Reconstruct the reproducible split indices.
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X))

    n_train = int(len(X) * ratios[0])
    n_val = int(len(X) * ratios[1])

    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]

    output_dir.mkdir(parents=True, exist_ok=True)

    split_path = output_dir / f"{equation_id}_seed{seed}_splits.npz"

    np.savez_compressed(
        split_path,
        X_train=splits["train"][0],
        y_train=splits["train"][1],
        X_validation=splits["validation"][0],
        y_validation=splits["validation"][1],
        X_test=splits["test"][0],
        y_test=splits["test"][1],
        train_indices=train_indices,
        validation_indices=val_indices,
        test_indices=test_indices,
        equation_id=equation_id,
        expression=expression,
        variables=variables,
        domain=domain,
        seed=seed,
    )

    source_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()

    manifest = {
        "equation_id": equation_id,
        "expression": expression,
        "seed": seed,
        "split_seed": seed,
        "source_dataset": dataset_path.name,
        "source_sha256": source_hash,
        "split_file": split_path.name,
        "split_sha256": split_hash,
        "ratios": list(ratios),
        "n_samples": int(len(X)),
        "split_sizes": {
            "train": int(len(train_indices)),
            "validation": int(len(val_indices)),
            "test": int(len(test_indices)),
        },
        "variables": variables.tolist(),
        "domain": domain.tolist(),
        "method": "random_permutation",
    }

    manifest_path = split_path.with_suffix(".json")

    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    return {
        "split_path": split_path,
        "manifest_path": manifest_path,
        "splits": splits,
    }
