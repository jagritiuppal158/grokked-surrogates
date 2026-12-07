import numpy as np
import sympy as sp

from src.sr.verify_sympy import check_recovery


def test_checker_accepts_rewritten_true_formula():
    # y = 0.5*m*v^2, expressed in multiple algebraically equivalent ways.
    fn = lambda X: 0.5 * X[:, 0] * X[:, 1] ** 2
    X = np.random.default_rng(0).uniform(1.0, 5.0, (500, 2))
    names = ["m", "v"]
    for formula in [
        "0.5*m*v**2",
        "m*v*v/2",
        "0.50001*m*v**2",
        "v**2*m/2.0",
    ]:
        result = check_recovery(fn, sp.sympify(formula), names, X)
        assert result["structural"], (formula, result)


def test_checker_rejects_wrong_formulas():
    fn = lambda X: 0.5 * X[:, 0] * X[:, 1] ** 2
    X = np.random.default_rng(1).uniform(1.0, 5.0, (500, 2))
    names = ["m", "v"]
    for formula in ["m*v", "m*v**3", "m + v**2"]:
        result = check_recovery(fn, sp.sympify(formula), names, X)
        assert not result["structural"], (formula, result)
