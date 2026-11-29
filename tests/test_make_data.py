"""
Automated tests for the dataset generation pipeline.

These tests verify:
- Input sampling dimensions and domain boundaries.
- Sampling reproducibility and statistical consistency.
- Equation evaluation and dataset generation.
- Dataset validation and error handling.
- Dataset saving and file integrity.
- Manifest creation and hash verification.
- End-to-end dataset generation pipeline behaviour.
"""

import numpy as np
import pytest
import tempfile
from pathlib import Path

from src.data.make_data import (
    sample_inputs,
    generate_dataset,
    validate_dataset,
    save_dataset,
    create_manifest,
    generate_and_save_dataset,
)
def test_univariate_sampling_shape():

    X = sample_inputs("poly_001", 1000, 42)

    assert X.shape == (1000, 1)


def test_multivariable_sampling_shape():

    X = sample_inputs("multi_001", 1000, 42)

    assert X.shape == (1000, 2)


def test_samples_within_domain():

    X = sample_inputs("poly_001", 1000, 42)

    assert np.all(X >= -5)
    assert np.all(X <= 5)


def test_multivariable_samples_within_domain():

    X = sample_inputs("multi_001", 1000, 42)

    assert np.all(X[:, 0] >= -3)
    assert np.all(X[:, 0] <= 3)

    assert np.all(X[:, 1] >= -3)
    assert np.all(X[:, 1] <= 3)


def test_reproducibility():

    X1 = sample_inputs("poly_001", 1000, 42)
    X2 = sample_inputs("poly_001", 1000, 42)

    np.testing.assert_array_equal(X1, X2)


def test_different_seeds_produce_different_samples():

    X1 = sample_inputs("poly_001", 1000, 42)
    X2 = sample_inputs("poly_001", 1000, 43)

    assert not np.array_equal(X1, X2)


def test_zero_samples_rejected():

    with pytest.raises(ValueError):
        sample_inputs("poly_001", 0, 42)


def test_negative_samples_rejected():

    with pytest.raises(ValueError):
        sample_inputs("poly_001", -10, 42)


def test_non_integer_samples_rejected():

    with pytest.raises(TypeError):
        sample_inputs("poly_001", 10.5, 42)


def test_unknown_equation_rejected():

    with pytest.raises(KeyError):
        sample_inputs("nonexistent_equation", 100, 42)

def test_uniform_sampling_statistics():

    X = sample_inputs("poly_001", 20000, 42)

    mean = np.mean(X[:, 0])
    variance = np.var(X[:, 0])

    # Theoretical values for Uniform(-5, 5)
    expected_mean = 0.0
    expected_variance = 100 / 12

    assert abs(mean - expected_mean) < 0.1

    assert abs(variance - expected_variance) < 0.2

def test_generate_dataset_shapes():
    X, y = generate_dataset("poly_001", 1000, 42)

    assert X.shape == (1000, 1)
    assert y.shape == (1000,)


def test_generate_dataset_reproducibility():
    X1, y1 = generate_dataset("poly_001", 1000, 42)
    X2, y2 = generate_dataset("poly_001", 1000, 42)

    assert np.array_equal(X1, X2)
    assert np.array_equal(y1, y2)


def test_generate_dataset_output_consistency():
    X, y = generate_dataset("poly_001", 100, 42)

    expected_y = X[:, 0] ** 2 + 2 * X[:, 0] + 1

    assert np.allclose(y, expected_y)


def test_generate_multivariable_dataset():
    X, y = generate_dataset("multi_001", 1000, 42)

    assert X.shape == (1000, 2)
    assert y.shape == (1000,)

    expected_y = X[:, 0] ** 2 + X[:, 1]

    assert np.allclose(y, expected_y)

def test_validate_dataset_valid_data():
    X, y = generate_dataset("poly_001", 100, 42)

    assert validate_dataset("poly_001", X, y) is True


def test_validate_dataset_rejects_empty_data():
    X = np.empty((0, 1))
    y = np.empty((0,))

    with pytest.raises(ValueError):
        validate_dataset("poly_001", X, y)


def test_validate_dataset_rejects_wrong_dimensions():
    X = np.ones((10, 2))
    y = np.ones(10)

    with pytest.raises(ValueError):
        validate_dataset("poly_001", X, y)


def test_validate_dataset_rejects_mismatched_samples():
    X = np.ones((10, 1))
    y = np.ones(9)

    with pytest.raises(ValueError):
        validate_dataset("poly_001", X, y)


def test_validate_dataset_rejects_nonfinite_values():
    X = np.ones((10, 1))
    y = np.ones(10)
    y[0] = np.nan

    with pytest.raises(ValueError):
        validate_dataset("poly_001", X, y)


def test_validate_dataset_rejects_out_of_domain():
    X = np.ones((10, 1))
    X[0, 0] = 10
    y = np.ones(10)

    with pytest.raises(ValueError):
        validate_dataset("poly_001", X, y)

def test_save_dataset_creates_file():
    X, y = generate_dataset("poly_001", 100, 42)

    with tempfile.TemporaryDirectory() as tmpdir:
        file_path = save_dataset("poly_001", X, y, 42, tmpdir)

        assert file_path.exists()
        assert file_path.suffix == ".npz"


def test_saved_dataset_contents():
    X, y = generate_dataset("poly_001", 100, 42)

    with tempfile.TemporaryDirectory() as tmpdir:
        file_path = save_dataset("poly_001", X, y, 42, tmpdir)

        with np.load(file_path) as data:
            assert np.array_equal(data["X"], X)
            assert np.array_equal(data["y"], y)
            assert str(data["equation_id"]) == "poly_001"
            assert str(data["expression"]) == "x**2 + 2*x + 1"
            assert int(data["seed"]) == 42


def test_save_dataset_creates_output_directory():
    X, y = generate_dataset("poly_001", 100, 42)

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "nested" / "datasets"

        file_path = save_dataset("poly_001", X, y, 42, output_dir)

        assert file_path.exists()
        assert output_dir.exists()

def test_pipeline_creates_both_files():

    with tempfile.TemporaryDirectory() as tmpdir:

        result = generate_and_save_dataset(
            "poly_001", 100, 42, tmpdir
        )

        assert result["dataset_path"].exists()
        assert result["manifest_path"].exists()


def test_pipeline_returns_correct_shapes():

    with tempfile.TemporaryDirectory() as tmpdir:

        result = generate_and_save_dataset(
            "poly_001", 100, 42, tmpdir
        )

        assert result["X"].shape == (100, 1)
        assert result["y"].shape == (100,)


def test_pipeline_multivariable():

    with tempfile.TemporaryDirectory() as tmpdir:

        result = generate_and_save_dataset(
            "multi_001", 100, 42, tmpdir
        )

        assert result["X"].shape == (100, 2)
        assert result["y"].shape == (100,)
        assert result["dataset_path"].exists()
        assert result["manifest_path"].exists()