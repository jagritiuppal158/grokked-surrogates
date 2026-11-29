
"""
Dataset splitting utilities.

Splits generated datasets into training, validation, and test subsets
while ensuring reproducibility and preventing sample overlap.
"""

import numpy as np


def split_dataset(
    X,
    y,
    ratios=(0.70, 0.15, 0.15),
    seed=42,
):
    """
    Split a dataset into training, validation, and test subsets.

    Parameters
    ----------
    X : numpy.ndarray
        Input features with shape (N, D).
    y : numpy.ndarray
        Target values with shape (N,).
    ratios : tuple
        Proportions for train, validation, and test.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        Dictionary containing train, validation, and test tuples.
        Each tuple contains (X_subset, y_subset).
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
