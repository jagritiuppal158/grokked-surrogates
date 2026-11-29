
"""
Dataset integrity auditing utilities.

Independently audits generated datasets and their train/validation/test
splits, including hashes, metadata, validity, index consistency,
source correspondence, and reproducibility.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from src.data.equations import get_equation
from src.data.make_data import generate_dataset, validate_dataset


def _sha256(file_path):
    """Calculate the SHA-256 hash of a file."""
    return hashlib.sha256(Path(file_path).read_bytes()).hexdigest()


def _record_check(checks, name, passed, details=""):
    """Record an individual audit result."""
    checks.append(
        {
            "name": name,
            "passed": bool(passed),
            "details": details,
        }
    )


def audit_dataset(
    equation_id,
    seed,
    dataset_dir="data/generated",
    split_dir="data/splits",
    verify_reproducibility=True,
):
    """
    Audit a generated dataset and its corresponding split artifacts.

    Checks:
    - Generated dataset file and manifest existence.
    - Generated dataset SHA-256.
    - Generated dataset metadata.
    - Dataset validity and equation domains.
    - Optional reproducibility.
    - Split file and manifest existence.
    - Split file SHA-256.
    - Split metadata consistency.
    - Split sizes.
    - Split indices and overlap.
    - Split arrays correspond to source data.

    Returns a structured audit report.
    """

    dataset_dir = Path(dataset_dir)
    split_dir = Path(split_dir)

    dataset_path = dataset_dir / f"{equation_id}_seed{seed}.npz"
    dataset_manifest_path = dataset_path.with_suffix(".json")

    split_path = split_dir / f"{equation_id}_seed{seed}_splits.npz"
    split_manifest_path = split_path.with_suffix(".json")

    checks = []

    # ---------------------------------------------------------
    # 1. Check file existence
    # ---------------------------------------------------------

    _record_check(
        checks,
        "dataset_file_exists",
        dataset_path.exists(),
        str(dataset_path),
    )

    _record_check(
        checks,
        "dataset_manifest_exists",
        dataset_manifest_path.exists(),
        str(dataset_manifest_path),
    )

    _record_check(
        checks,
        "split_file_exists",
        split_path.exists(),
        str(split_path),
    )

    _record_check(
        checks,
        "split_manifest_exists",
        split_manifest_path.exists(),
        str(split_manifest_path),
    )

    missing_files = [
        path
        for path in (
            dataset_path,
            dataset_manifest_path,
            split_path,
            split_manifest_path,
        )
        if not path.exists()
    ]

    if missing_files:
        return {
            "equation_id": equation_id,
            "seed": seed,
            "passed": False,
            "checks": checks,
            "failed_checks": [
                check["name"]
                for check in checks
                if not check["passed"]
            ],
        }

    # ---------------------------------------------------------
    # 2. Load source dataset and manifest
    # ---------------------------------------------------------

    with np.load(dataset_path, allow_pickle=False) as data:
        X = data["X"]
        y = data["y"]

        stored_equation_id = str(data["equation_id"].item())
        stored_expression = str(data["expression"].item())
        stored_seed = int(data["seed"].item())
        stored_variables = data["variables"].tolist()
        stored_domain = data["domain"].tolist()

    with dataset_manifest_path.open("r", encoding="utf-8") as file:
        dataset_manifest = json.load(file)

    # ---------------------------------------------------------
    # 3. Source dataset integrity
    # ---------------------------------------------------------

    actual_dataset_hash = _sha256(dataset_path)

    _record_check(
        checks,
        "dataset_hash",
        actual_dataset_hash == dataset_manifest.get("sha256"),
        "Actual file hash matches the dataset manifest.",
    )

    _record_check(
        checks,
        "dataset_equation_id",
        stored_equation_id == equation_id
        == dataset_manifest.get("equation_id"),
    )

    _record_check(
        checks,
        "dataset_seed",
        stored_seed == seed
        == dataset_manifest.get("seed"),
    )

    _record_check(
        checks,
        "dataset_expression",
        stored_expression == dataset_manifest.get("expression"),
    )

    _record_check(
        checks,
        "dataset_filename",
        dataset_manifest.get("dataset_file") == dataset_path.name,
    )

    _record_check(
        checks,
        "dataset_variables",
        stored_variables == dataset_manifest.get("variables"),
    )

    _record_check(
        checks,
        "dataset_domain",
        np.array_equal(
            np.asarray(stored_domain),
            np.asarray(dataset_manifest.get("domain")),
        ),
    )

    _record_check(
        checks,
        "dataset_sample_count",
        X.shape[0] == dataset_manifest.get("n_samples"),
    )

    _record_check(
        checks,
        "dataset_input_dimension",
        X.shape[1] == dataset_manifest.get("input_dimension"),
    )

    # ---------------------------------------------------------
    # 4. Equation and dataset validity
    # ---------------------------------------------------------

    try:
        validate_dataset(equation_id, X, y)
        dataset_valid = True
        validation_details = "Dataset passed equation and numerical validation."
    except (ValueError, TypeError, KeyError) as error:
        dataset_valid = False
        validation_details = str(error)

    _record_check(
        checks,
        "dataset_validation",
        dataset_valid,
        validation_details,
    )

    equation = get_equation(equation_id)

    _record_check(
        checks,
        "equation_expression",
        equation.expression == stored_expression,
    )

    _record_check(
        checks,
        "equation_variables",
        list(equation.variables) == stored_variables,
    )

    _record_check(
        checks,
        "equation_domain",
        np.array_equal(
            np.asarray(equation.domain),
            np.asarray(stored_domain),
        ),
    )

    # ---------------------------------------------------------
    # 5. Reproducibility
    # ---------------------------------------------------------

    if verify_reproducibility:

        try:
            X_reproduced, y_reproduced = generate_dataset(
                equation_id,
                X.shape[0],
                seed,
            )

            reproducible = (
                np.array_equal(X, X_reproduced)
                and np.array_equal(y, y_reproduced)
            )

            details = (
                "Regenerated X and y exactly match the saved arrays."
                if reproducible
                else "Regenerated arrays differ from saved arrays."
            )

        except (ValueError, TypeError, KeyError) as error:
            reproducible = False
            details = str(error)

        _record_check(
            checks,
            "reproducibility",
            reproducible,
            details,
        )

    # ---------------------------------------------------------
    # 6. Load split dataset and manifest
    # ---------------------------------------------------------

    with np.load(split_path, allow_pickle=False) as data:
        X_train = data["X_train"]
        y_train = data["y_train"]

        X_validation = data["X_validation"]
        y_validation = data["y_validation"]

        X_test = data["X_test"]
        y_test = data["y_test"]

        train_indices = data["train_indices"]
        validation_indices = data["validation_indices"]
        test_indices = data["test_indices"]

        split_equation_id = str(data["equation_id"].item())
        split_expression = str(data["expression"].item())
        split_seed = int(data["seed"].item())
        split_variables = data["variables"].tolist()
        split_domain = data["domain"].tolist()

    with split_manifest_path.open("r", encoding="utf-8") as file:
        split_manifest = json.load(file)

    # ---------------------------------------------------------
    # 7. Split integrity and metadata
    # ---------------------------------------------------------

    actual_split_hash = _sha256(split_path)

    _record_check(
        checks,
        "split_hash",
        actual_split_hash == split_manifest.get("split_sha256"),
        "Actual split file hash matches the split manifest.",
    )

    _record_check(
        checks,
        "split_equation_id",
        split_equation_id == equation_id
        == split_manifest.get("equation_id"),
    )

    _record_check(
        checks,
        "split_seed",
        split_seed == seed
        == split_manifest.get("seed")
        == split_manifest.get("split_seed"),
    )

    _record_check(
        checks,
        "split_expression",
        split_expression == stored_expression
        == split_manifest.get("expression"),
    )

    _record_check(
        checks,
        "split_filename",
        split_manifest.get("split_file") == split_path.name,
    )

    _record_check(
        checks,
        "split_variables",
        split_variables == stored_variables
        == split_manifest.get("variables"),
    )

    _record_check(
        checks,
        "split_domain",
        np.array_equal(
            np.asarray(split_domain),
            np.asarray(stored_domain),
        )
        and np.array_equal(
            np.asarray(split_domain),
            np.asarray(split_manifest.get("domain")),
        ),
    )

    _record_check(
        checks,
        "split_source_filename",
        split_manifest.get("source_dataset") == dataset_path.name,
    )

    _record_check(
        checks,
        "split_source_hash",
        split_manifest.get("source_sha256") == actual_dataset_hash,
    )

    # ---------------------------------------------------------
    # 8. Split sizes
    # ---------------------------------------------------------

    actual_sizes = {
        "train": len(X_train),
        "validation": len(X_validation),
        "test": len(X_test),
    }

    _record_check(
        checks,
        "split_sizes",
        actual_sizes == split_manifest.get("split_sizes"),
        str(actual_sizes),
    )

    _record_check(
        checks,
        "split_sample_count",
        sum(actual_sizes.values()) == len(X),
    )

    _record_check(
        checks,
        "split_input_dimensions",
        X_train.ndim == 2
        and X_validation.ndim == 2
        and X_test.ndim == 2
        and X_train.shape[1] == X.shape[1]
        and X_validation.shape[1] == X.shape[1]
        and X_test.shape[1] == X.shape[1],
    )

    # ---------------------------------------------------------
    # 9. Split index integrity
    # ---------------------------------------------------------

    all_indices = np.concatenate(
        [train_indices, validation_indices, test_indices]
    )

    indices_valid = (
        all_indices.ndim == 1
        and len(all_indices) == len(X)
        and len(np.unique(all_indices)) == len(X)
        and np.array_equal(
            np.sort(all_indices),
            np.arange(len(X)),
        )
    )

    _record_check(
        checks,
        "split_indices",
        indices_valid,
        "Indices form a complete, unique partition of the source dataset.",
    )

    # ---------------------------------------------------------
    # 10. Verify split arrays against source dataset
    # ---------------------------------------------------------

    correspondence_valid = (
        np.array_equal(X_train, X[train_indices])
        and np.array_equal(y_train, y[train_indices])
        and np.array_equal(X_validation, X[validation_indices])
        and np.array_equal(y_validation, y[validation_indices])
        and np.array_equal(X_test, X[test_indices])
        and np.array_equal(y_test, y[test_indices])
    )

    _record_check(
        checks,
        "split_source_correspondence",
        correspondence_valid,
        "Saved split arrays correspond to the source dataset indices.",
    )

    # ---------------------------------------------------------
    # 11. Split ratio metadata
    # ---------------------------------------------------------

    ratios = split_manifest.get("ratios", [])

    ratios_valid = (
        len(ratios) == 3
        and np.all(np.isfinite(ratios))
        and np.all(np.asarray(ratios) > 0)
        and np.isclose(np.sum(ratios), 1.0)
    )

    _record_check(
        checks,
        "split_ratios",
        ratios_valid,
        str(ratios),
    )

    # ---------------------------------------------------------
    # 12. Final report
    # ---------------------------------------------------------

    failed_checks = [
        check["name"]
        for check in checks
        if not check["passed"]
    ]

    return {
        "equation_id": equation_id,
        "seed": seed,
        "passed": len(failed_checks) == 0,
        "total_checks": len(checks),
        "passed_checks": len(checks) - len(failed_checks),
        "failed_checks": failed_checks,
        "checks": checks,
    }


def audit_configured_datasets(
    config_path="configs/data.yaml",
    verify_reproducibility=True,
):
    """
    Audit every equation and seed in the generation configuration.
    """

    from src.data.config import load_data_config

    config = load_data_config(config_path)

    dataset_config = config["dataset"]
    equations = config["equations"]
    seeds = dataset_config["seeds"]

    dataset_dir = dataset_config["output_dir"]

    splitting_config = config.get("splitting", {})
    split_dir = splitting_config.get("output_dir", "data/splits")

    results = []

    for equation_id in equations:
        for seed in seeds:

            result = audit_dataset(
                equation_id=equation_id,
                seed=seed,
                dataset_dir=dataset_dir,
                split_dir=split_dir,
                verify_reproducibility=verify_reproducibility,
            )

            results.append(result)

    return {
        "results": results,
        "total_datasets": len(results),
        "passed_datasets": sum(
            result["passed"] for result in results
        ),
        "failed_datasets": sum(
            not result["passed"] for result in results
        ),
        "passed": all(result["passed"] for result in results),
    }
