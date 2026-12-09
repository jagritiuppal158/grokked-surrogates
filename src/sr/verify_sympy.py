"""Structural and exact symbolic-recovery checks against the true clean function."""
from __future__ import annotations

import numpy as np
import sympy as sp
from scipy.optimize import least_squares


def as_sympy(candidate, names):
    """Normalize a PySR candidate to a SymPy expression with the supplied variables."""
    if isinstance(candidate, sp.Expr):
        return candidate
    symbols = {str(name): sp.Symbol(str(name)) for name in names}
    return sp.sympify(str(candidate), locals=symbols)


def _is_fixed_number(atom) -> bool:
    """Retain common structural integers (exponents/identity constants) as in the guide."""
    try:
        value = float(atom)
    except (TypeError, ValueError):
        return False
    return any(value == fixed for fixed in (0.0, 1.0, 2.0, -1.0))


def check_recovery(fn_true, cand, names, X_clean, tol: float = 1e-8,
                   rel: float = 0.01, y_true=None):
    """Refit candidate numeric constants to the true clean outputs.

    Structural recovery (primary) is based on the normalized residual after refitting
    constants. Exact recovery (secondary) additionally checks printed constants within
    ``rel`` of the refitted constants. ``fn_true`` must accept an (n_samples, n_vars) X.
    """
    try:
        X = np.asarray(X_clean, dtype=np.float64)
        names = [str(n) for n in names]
        if X.ndim != 2 or X.shape[1] != len(names) or X.shape[0] == 0:
            raise ValueError("X_clean shape does not match variable names")
        if not np.isfinite(X).all():
            raise ValueError("X_clean contains NaN or Inf")

        expr = as_sympy(cand, names)
        variables = [sp.Symbol(name) for name in names]
        y = (np.asarray(y_true, dtype=np.float64).reshape(-1) if y_true is not None
             else np.asarray(fn_true(X), dtype=np.float64).reshape(-1))
        if y.shape != (X.shape[0],) or not np.isfinite(y).all():
            raise ValueError("True clean outputs are invalid")

        constants = sorted(
            [a for a in expr.atoms(sp.Number) if not _is_fixed_number(a)],
            key=sp.default_sort_key,
        )
        coeff_symbols = list(sp.symbols(f"c0:{len(constants)}")) if constants else []
        skeleton = expr.xreplace(dict(zip(constants, coeff_symbols)))
        fn_candidate = sp.lambdify(variables + coeff_symbols, skeleton, modules="numpy")
        printed = np.asarray([float(c) for c in constants], dtype=np.float64)

        scale = float(np.std(y))
        if not np.isfinite(scale) or scale <= 1e-15:
            scale = max(float(np.sqrt(np.mean(np.square(y)))), 1e-12)

        def residual(coeffs):
            with np.errstate(all="ignore"):
                prediction = np.asarray(fn_candidate(*[X[:, j] for j in range(X.shape[1])],
                                                     *coeffs), dtype=np.float64)
                prediction = np.broadcast_to(prediction, y.shape)
                r = (prediction - y) / scale
            if not np.isfinite(r).all():
                return np.full_like(y, 1e100)
            return r

        if printed.size:
            # Optimize dimensionless coefficient coordinates. This matters for the
            # SRSD equations, whose physical constants can be as small as 1e-34.
            # Scaling each nonzero initial coefficient to magnitude ~1 prevents
            # finite-difference steps from overwhelming tiny constants.
            parameter_scale = np.where(printed != 0.0, np.abs(printed), 1.0)
            z0 = printed / parameter_scale

            def scaled_residual(z):
                return residual(np.asarray(z, dtype=np.float64) * parameter_scale)

            fit = least_squares(scaled_residual, z0, max_nfev=5000)
            fitted = np.asarray(fit.x, dtype=np.float64) * parameter_scale
        else:
            fitted = printed.copy()

        r = residual(fitted)
        normalized_mse = float(np.mean(np.square(r))) if np.isfinite(r).all() else float("inf")
        structural = bool(np.isfinite(normalized_mse) and normalized_mse < float(tol))
        if printed.size:
            close = np.all(np.abs(printed - fitted) <= float(rel) * np.maximum(np.abs(fitted), 1e-12))
        else:
            close = True
        exact = bool(structural and close)
        return {
            "structural": structural,
            "exact": exact,
            "normalized_mse": normalized_mse,
            "printed_constants": printed.tolist(),
            "refit_constants": fitted.tolist(),
            "error": None,
        }
    except Exception as exc:
        return {
            "structural": False,
            "exact": False,
            "normalized_mse": float("inf"),
            "printed_constants": [],
            "refit_constants": [],
            "error": f"{type(exc).__name__}: {exc}",
        }
