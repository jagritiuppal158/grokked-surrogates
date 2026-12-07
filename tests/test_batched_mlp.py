import numpy as np
import torch
from src.train.batched_mlp import BatchedMLP, standardise


def test_batched_matches_single():
    X = torch.randn(20, 3)
    big = BatchedMLP(3, 16, 2, "tanh", 1.0, seeds=(11, 22, 33))
    one = BatchedMLP(3, 16, 2, "tanh", 1.0, seeds=(22,))
    assert torch.allclose(big(X)[1], one(X)[0], atol=1e-6)


def test_replicates_independent_gradients():
    X, y = torch.randn(20, 3), torch.randn(3, 20)
    m = BatchedMLP(3, 16, 2, "tanh", 1.0, seeds=(1, 2, 3))
    ((m(X)[0] - y[0]) ** 2).mean().backward()
    assert m.W[0].grad[0].abs().sum() > 0
    assert m.W[0].grad[1].abs().sum() == 0 and m.W[0].grad[2].abs().sum() == 0


def test_alpha_scales_initial_weight_norm():
    n1 = BatchedMLP(3, 64, 3, "silu", 1.0, seeds=(5,)).weight_norm()
    n3 = BatchedMLP(3, 64, 3, "silu", 3.0, seeds=(5,)).weight_norm()
    assert abs(float(n3 / n1) - 3.0) < 1e-5


def test_same_seed_same_init():
    a = BatchedMLP(3, 16, 2, "tanh", 1.0, seeds=(9,)); b = BatchedMLP(3, 16, 2, "tanh", 1.0, seeds=(9,))
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


def test_standardise_survives_tiny_scale():
    rng = np.random.default_rng(0)
    X = np.stack([rng.normal(size=50), rng.normal(size=50) * 3e-29, np.full(50, 2.0)], 1)
    Xs, ys, st = standardise(X, rng.normal(size=50) * 1e-20)
    assert abs(Xs[:, 1].std() - 1) < 1e-9 and abs(ys.std() - 1) < 1e-9
    assert np.allclose(Xs[:, 2], 0)
