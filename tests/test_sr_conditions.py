import numpy as np

from src.sr.worker import prepare_training_data


def test_p0_uses_training_split_only():
    train_X = np.array([[1.0], [2.0]])
    train_y = np.array([3.0, 5.0])
    data = {
        "X_train": train_X,
        "y_train": train_y,
        "X_sel": np.array([[100.0]]),
        "y_sel": np.array([200.0]),
        "X_mon": np.array([[300.0]]),
        "yc_mon": np.array([400.0]),
    }
    X, y = prepare_training_data("P0", data, {"variables": ["x"]}, 2, 0.0, 0)
    np.testing.assert_array_equal(X, train_X)
    np.testing.assert_array_equal(y, train_y)


def test_oracle_uses_true_function_at_shared_query_inputs():
    query = np.array([[2.0], [3.0], [4.0]])
    seen = {}

    def query_fn(spec, N, noise, rep, M):
        seen.update(N=N, noise=noise, rep=rep, M=M)
        return query

    spec = {
        "variables": ["x"],
        "fn": lambda X: X[:, 0] ** 2 + 1.0,
    }
    X, y = prepare_training_data(
        "ORACLE", {}, spec, N=64, noise=0.0, rep=2, M=3, query_fn=query_fn
    )
    np.testing.assert_array_equal(X, query)
    np.testing.assert_array_equal(y, np.array([5.0, 10.0, 17.0]))
    assert seen == {"N": 64, "noise": 0.0, "rep": 2, "M": 3}
