
import json

import numpy as np
import pytest

from src.data.split import split_dataset, split_and_save_dataset
from src.data.make_data import generate_and_save_dataset


# --------------------------------------------------
# Basic splitting tests
# --------------------------------------------------

def create_data(n=100):
    X = np.arange(n * 2, dtype=float).reshape(n, 2)
    y = np.arange(n, dtype=float)
    return X, y


def test_split_returns_expected_keys():
    X, y = create_data()
    result = split_dataset(X, y)

    assert set(result.keys()) == {"train", "validation", "test"}


def test_split_default_sizes():
    X, y = create_data(100)
    result = split_dataset(X, y)

    assert len(result["train"][0]) == 70
    assert len(result["validation"][0]) == 15
    assert len(result["test"][0]) == 15


def test_split_shapes():
    X, y = create_data()
    result = split_dataset(X, y)

    for X_split, y_split in result.values():
        assert X_split.ndim == 2
        assert y_split.ndim == 1
        assert len(X_split) == len(y_split)


def test_split_preserves_total_samples():
    X, y = create_data()
    result = split_dataset(X, y)

    total = sum(len(part[0]) for part in result.values())
    assert total == len(X)


def test_split_reproducibility():
    X, y = create_data()

    first = split_dataset(X, y, seed=42)
    second = split_dataset(X, y, seed=42)

    for key in first:
        np.testing.assert_array_equal(first[key][0], second[key][0])
        np.testing.assert_array_equal(first[key][1], second[key][1])


def test_different_seeds_change_split():
    X, y = create_data()

    first = split_dataset(X, y, seed=42)
    second = split_dataset(X, y, seed=123)

    assert not np.array_equal(first["train"][0], second["train"][0])



def test_split_no_overlap():
    X, y = create_data()

    result = split_dataset(X, y, seed=42)

    combined = np.concatenate([
        result["train"][0],
        result["validation"][0],
        result["test"][0],
    ])

    assert len(combined) == len(X)
    assert len(np.unique(combined, axis=0)) == len(X)


def test_split_custom_ratios():
    X, y = create_data(100)
    result = split_dataset(X, y, ratios=(0.8, 0.1, 0.1))

    assert len(result["train"][0]) == 80
    assert len(result["validation"][0]) == 10
    assert len(result["test"][0]) == 10


def test_split_invalid_X_dimension():
    X = np.arange(100)
    y = np.arange(100)

    with pytest.raises(ValueError):
        split_dataset(X, y)


def test_split_invalid_y_dimension():
    X = np.arange(200).reshape(100, 2)
    y = np.arange(200).reshape(100, 2)

    with pytest.raises(ValueError):
        split_dataset(X, y)


def test_split_mismatched_lengths():
    X = np.arange(200).reshape(100, 2)
    y = np.arange(99)

    with pytest.raises(ValueError):
        split_dataset(X, y)


def test_split_invalid_ratios():
    X, y = create_data()

    with pytest.raises(ValueError):
        split_dataset(X, y, ratios=(0.5, 0.3, 0.3))


def test_split_nonpositive_ratios():
    X, y = create_data()

    with pytest.raises(ValueError):
        split_dataset(X, y, ratios=(1.0, 0.0, 0.0))


# --------------------------------------------------
# Integration tests
# --------------------------------------------------

def generate_test_dataset(tmp_path):
    dataset_dir = tmp_path / "generated"

    generate_and_save_dataset(
        equation_id="poly_001",
        n_samples=100,
        seed=42,
        output_dir=dataset_dir,
    )

    return dataset_dir


def test_split_and_save_creates_files(tmp_path):
    dataset_dir = generate_test_dataset(tmp_path)
    output_dir = tmp_path / "splits"

    result = split_and_save_dataset(
        equation_id="poly_001",
        seed=42,
        dataset_dir=dataset_dir,
        output_dir=output_dir,
    )

    assert result["split_path"].exists()
    assert result["manifest_path"].exists()


def test_split_and_save_creates_manifest(tmp_path):
    dataset_dir = generate_test_dataset(tmp_path)

    result = split_and_save_dataset(
        equation_id="poly_001",
        seed=42,
        dataset_dir=dataset_dir,
        output_dir=tmp_path / "splits",
    )

    with result["manifest_path"].open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    assert manifest["equation_id"] == "poly_001"
    assert manifest["seed"] == 42
    assert manifest["n_samples"] == 100
    assert manifest["split_sizes"]["train"] == 70
    assert manifest["split_sizes"]["validation"] == 15
    assert manifest["split_sizes"]["test"] == 15


def test_split_and_save_npz_contents(tmp_path):
    dataset_dir = generate_test_dataset(tmp_path)

    result = split_and_save_dataset(
        equation_id="poly_001",
        seed=42,
        dataset_dir=dataset_dir,
        output_dir=tmp_path / "splits",
    )

    with np.load(result["split_path"], allow_pickle=False) as data:
        assert len(data["X_train"]) == 70
        assert len(data["X_validation"]) == 15
        assert len(data["X_test"]) == 15

        assert len(data["y_train"]) == 70
        assert len(data["y_validation"]) == 15
        assert len(data["y_test"]) == 15


def test_split_and_save_indices_have_no_overlap(tmp_path):
    dataset_dir = generate_test_dataset(tmp_path)

    result = split_and_save_dataset(
        equation_id="poly_001",
        seed=42,
        dataset_dir=dataset_dir,
        output_dir=tmp_path / "splits",
    )

    with np.load(result["split_path"], allow_pickle=False) as data:
        indices = np.concatenate([
            data["train_indices"],
            data["validation_indices"],
            data["test_indices"],
        ])

    assert len(indices) == 100
    assert len(np.unique(indices)) == 100


def test_split_and_save_reproducibility(tmp_path):
    dataset_dir = generate_test_dataset(tmp_path)

    first = split_and_save_dataset(
        equation_id="poly_001",
        seed=42,
        dataset_dir=dataset_dir,
        output_dir=tmp_path / "splits1",
    )

    second = split_and_save_dataset(
        equation_id="poly_001",
        seed=42,
        dataset_dir=dataset_dir,
        output_dir=tmp_path / "splits2",
    )

    with np.load(first["split_path"], allow_pickle=False) as data1:
        train1 = data1["X_train"].copy()

    with np.load(second["split_path"], allow_pickle=False) as data2:
        train2 = data2["X_train"].copy()

    np.testing.assert_array_equal(train1, train2)


def test_split_and_save_missing_dataset(tmp_path):
    with pytest.raises(FileNotFoundError):
        split_and_save_dataset(
            equation_id="poly_001",
            seed=42,
            dataset_dir=tmp_path / "missing",
            output_dir=tmp_path / "splits",
        )
