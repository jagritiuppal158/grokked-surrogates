
"""
Automated tests for dataset splitting.

Tests split sizes, reproducibility, leakage prevention,
input validation, and custom split ratios.
"""

import numpy as np
import pytest

from src.data.split import split_dataset


@pytest.fixture
def dataset():
    X = np.arange(200).reshape(100, 2)
    y = np.arange(100)
    return X, y


def test_split_sizes(dataset):
    X, y = dataset
    splits = split_dataset(X, y, seed=42)

    assert len(splits["train"][0]) == 70
    assert len(splits["validation"][0]) == 15
    assert len(splits["test"][0]) == 15


def test_split_reproducibility(dataset):
    X, y = dataset

    first = split_dataset(X, y, seed=42)
    second = split_dataset(X, y, seed=42)

    for name in ("train", "validation", "test"):
        np.testing.assert_array_equal(first[name][0], second[name][0])
        np.testing.assert_array_equal(first[name][1], second[name][1])


def test_different_seeds_produce_different_splits(dataset):
    X, y = dataset

    first = split_dataset(X, y, seed=42)
    second = split_dataset(X, y, seed=123)

    assert not np.array_equal(first["train"][1], second["train"][1])


def test_no_overlap_between_splits(dataset):
    X, y = dataset
    splits = split_dataset(X, y, seed=42)

    train = set(splits["train"][1])
    val = set(splits["validation"][1])
    test = set(splits["test"][1])

    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)


def test_all_samples_accounted_for(dataset):
    X, y = dataset
    splits = split_dataset(X, y, seed=42)

    combined = np.concatenate([
        splits["train"][1],
        splits["validation"][1],
        splits["test"][1],
    ])

    assert len(combined) == len(y)
    assert len(np.unique(combined)) == len(y)


def test_custom_ratios(dataset):
    X, y = dataset
    splits = split_dataset(X, y, ratios=(0.80, 0.10, 0.10))

    assert len(splits["train"][0]) == 80
    assert len(splits["validation"][0]) == 10
    assert len(splits["test"][0]) == 10


def test_multivariable_dataset():
    X = np.random.default_rng(42).random((100, 3))
    y = np.sum(X, axis=1)

    splits = split_dataset(X, y)

    assert splits["train"][0].shape[1] == 3


def test_rejects_wrong_input_dimensions():
    X = np.arange(100)
    y = np.arange(100)

    with pytest.raises(ValueError):
        split_dataset(X, y)


def test_rejects_mismatched_sample_counts():
    X = np.arange(20).reshape(10, 2)
    y = np.arange(9)

    with pytest.raises(ValueError):
        split_dataset(X, y)


def test_rejects_invalid_ratios():
    X = np.arange(200).reshape(100, 2)
    y = np.arange(100)

    with pytest.raises(ValueError):
        split_dataset(X, y, ratios=(0.5, 0.3, 0.3))


def test_rejects_zero_ratio():
    X = np.arange(200).reshape(100, 2)
    y = np.arange(100)

    with pytest.raises(ValueError):
        split_dataset(X, y, ratios=(1.0, 0.0, 0.0))


def test_rejects_non_finite_data():
    X = np.arange(20, dtype=float).reshape(10, 2)
    y = np.arange(10, dtype=float)

    X[0, 0] = np.nan

    with pytest.raises(ValueError):
        split_dataset(X, y)


def test_rejects_small_dataset():
    X = np.arange(4).reshape(2, 2)
    y = np.arange(2)

    with pytest.raises(ValueError):
        split_dataset(X, y)
