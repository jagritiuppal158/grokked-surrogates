
"""
Tests for dataset integrity auditing.
"""

import json

import numpy as np

from src.data.audit import audit_dataset, audit_configured_datasets
from src.data.make_data import generate_and_save_dataset
from src.data.split import split_and_save_dataset


def create_artifacts(tmp_path, n_samples=100):
    dataset_dir = tmp_path / "generated"
    split_dir = tmp_path / "splits"

    generate_and_save_dataset(
        equation_id="poly_001",
        n_samples=n_samples,
        seed=42,
        output_dir=dataset_dir,
    )

    split_and_save_dataset(
        equation_id="poly_001",
        seed=42,
        dataset_dir=dataset_dir,
        output_dir=split_dir,
    )

    return dataset_dir, split_dir


def test_audit_valid_dataset_and_splits(tmp_path):
    dataset_dir, split_dir = create_artifacts(tmp_path)

    result = audit_dataset(
        "poly_001",
        42,
        dataset_dir=dataset_dir,
        split_dir=split_dir,
    )

    assert result["passed"] is True
    assert result["failed_checks"] == []
    assert result["passed_checks"] == result["total_checks"]


def test_audit_detects_dataset_hash_mismatch(tmp_path):
    dataset_dir, split_dir = create_artifacts(tmp_path)

    manifest_path = dataset_dir / "poly_001_seed42.json"

    with manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    manifest["sha256"] = "invalid_hash"

    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    result = audit_dataset(
        "poly_001",
        42,
        dataset_dir=dataset_dir,
        split_dir=split_dir,
    )

    assert result["passed"] is False
    assert "dataset_hash" in result["failed_checks"]


def test_audit_detects_split_hash_mismatch(tmp_path):
    dataset_dir, split_dir = create_artifacts(tmp_path)

    split_manifest_path = split_dir / "poly_001_seed42_splits.json"

    with split_manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    manifest["split_sha256"] = "invalid_hash"

    with split_manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    result = audit_dataset(
        "poly_001",
        42,
        dataset_dir=dataset_dir,
        split_dir=split_dir,
    )

    assert result["passed"] is False
    assert "split_hash" in result["failed_checks"]


def test_audit_detects_missing_files(tmp_path):
    dataset_dir = tmp_path / "generated"
    split_dir = tmp_path / "splits"

    dataset_dir.mkdir()
    split_dir.mkdir()

    result = audit_dataset(
        "poly_001",
        42,
        dataset_dir=dataset_dir,
        split_dir=split_dir,
    )

    assert result["passed"] is False
    assert "dataset_file_exists" in result["failed_checks"]
    assert "dataset_manifest_exists" in result["failed_checks"]
    assert "split_file_exists" in result["failed_checks"]
    assert "split_manifest_exists" in result["failed_checks"]


def test_audit_reproducibility_check(tmp_path):
    dataset_dir, split_dir = create_artifacts(tmp_path)

    result = audit_dataset(
        "poly_001",
        42,
        dataset_dir=dataset_dir,
        split_dir=split_dir,
        verify_reproducibility=True,
    )

    reproducibility_check = next(
        check
        for check in result["checks"]
        if check["name"] == "reproducibility"
    )

    assert reproducibility_check["passed"] is True


def test_audit_detects_split_source_correspondence_failure(tmp_path):
    dataset_dir, split_dir = create_artifacts(tmp_path)

    split_path = split_dir / "poly_001_seed42_splits.npz"

    with np.load(split_path) as data:
        contents = {
            key: data[key].copy()
            for key in data.files
        }

    contents["X_test"][0, 0] += 1

    np.savez_compressed(split_path, **contents)

    result = audit_dataset(
        "poly_001",
        42,
        dataset_dir=dataset_dir,
        split_dir=split_dir,
    )

    assert result["passed"] is False
    assert "split_hash" in result["failed_checks"]
    assert "split_source_correspondence" in result["failed_checks"]


def test_audit_configured_datasets(tmp_path):
    dataset_dir, split_dir = create_artifacts(tmp_path)

    config_path = tmp_path / "data.yaml"

    config_path.write_text(
        f"""
dataset:
  output_dir: {dataset_dir.as_posix()}
  default_samples: 100
  seeds:
    - 42

equations:
  - poly_001

splitting:
  enabled: true
  output_dir: {split_dir.as_posix()}
  ratios:
    - 0.70
    - 0.15
    - 0.15
""",
        encoding="utf-8",
    )

    result = audit_configured_datasets(config_path)

    assert result["passed"] is True
    assert result["total_datasets"] == 1
    assert result["passed_datasets"] == 1
    assert result["failed_datasets"] == 0
