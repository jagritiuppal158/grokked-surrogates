"""Metrics for formula recovery and predictive quality."""
from __future__ import annotations
import numpy as np


def nmse(y_true, y_pred):
    y=np.asarray(y_true,float).reshape(-1); p=np.asarray(y_pred,float).reshape(-1)
    if y.shape!=p.shape: raise ValueError("y_true and y_pred shapes differ")
    if not np.isfinite(p).all(): return float("inf")
    denom=float(np.var(y))
    return float(np.mean((p-y)**2)/denom) if denom>0 else (0.0 if np.allclose(p,y) else float("inf"))


def finite_fraction(y_pred):
    p=np.asarray(y_pred,float); return float(np.isfinite(p).mean()) if p.size else 0.0


def structural_recovery(candidate, truth, symbols=None):
    """Return exact symbolic equivalence when SymPy can prove it; fail closed otherwise."""
    try:
        import sympy as sp
        syms=sp.symbols(symbols) if symbols else None
        a=sp.sympify(candidate,locals={str(s):s for s in syms} if syms else None)
        b=sp.sympify(truth,locals={str(s):s for s in syms} if syms else None)
        return bool(sp.simplify(a-b)==0)
    except Exception:
        return False


def exact_recovery(candidate, truth, symbols=None, rtol=0.01, atol=1e-12):
    """Structural recovery plus printed numeric constants within tolerance.

    The guide defines this as structural recovery plus printed constants within
    1% of the refit. The expression trees must have the same operators and
    symbols; corresponding numeric leaves are compared with ``rtol``/``atol``.
    """
    try:
        import sympy as sp
        syms = sp.symbols(symbols) if symbols else None
        local = {str(s): s for s in syms} if syms else None
        a = sp.sympify(candidate, locals=local)
        b = sp.sympify(truth, locals=local)

        def same_tree(x, y):
            if x.is_Number and y.is_Number:
                try:
                    return bool(np.isclose(float(x), float(y), rtol=rtol, atol=atol))
                except (TypeError, ValueError, OverflowError):
                    return x == y
            if x.func != y.func or len(x.args) != len(y.args):
                return False
            if not x.args:
                return x == y
            return all(same_tree(xi, yi) for xi, yi in zip(x.args, y.args))

        return bool(same_tree(a, b))
    except Exception:
        return False


def formula_complexity(expression):
    import sympy as sp
    return int(sp.count_ops(sp.sympify(expression), visual=False)+1)
