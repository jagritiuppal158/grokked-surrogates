"""Pre-registered selection of one formula using the held-out selection split."""
from __future__ import annotations

import numpy as np


def selection_nmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("Selection targets and predictions must be non-empty and aligned")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        return float("inf")
    variance = float(np.var(y_true))
    if not np.isfinite(variance) or variance <= 0.0:
        raise ValueError("Selection targets have zero or non-finite variance; NMSE undefined")
    return float(np.mean(np.square(y_pred - y_true)) / variance)


def select_formula(model, Xsel, ysel, eps: float = 0.05, floor: float = 1e-10):
    """Return (Hall-of-Fame row index, selection NMSE).

    All candidates are evaluated on Xsel/ysel. Among candidates no more than
    (1 + eps) times the best loss (with a small absolute floor), choose the
    lowest-complexity expression. Ties are resolved by loss then original row.
    PySR's own ``best`` selection is deliberately not used.
    """
    if eps < 0 or floor < 0:
        raise ValueError("eps and floor must be non-negative")
    Xsel = np.asarray(Xsel, dtype=np.float64)
    ysel = np.asarray(ysel, dtype=np.float64).reshape(-1)
    if Xsel.ndim != 2 or Xsel.shape[0] != ysel.size or ysel.size == 0:
        raise ValueError("Invalid selection split shapes")
    if not np.isfinite(Xsel).all() or not np.isfinite(ysel).all():
        raise ValueError("Selection split contains NaN or Inf")

    hof = getattr(model, "equations_", None)
    if hof is None or len(hof) == 0:
        raise ValueError("PySR returned an empty Hall of Fame")
    if "complexity" not in hof.columns:
        raise ValueError("Hall of Fame has no complexity column")

    losses = np.full(len(hof), np.inf, dtype=np.float64)
    for i in range(len(hof)):
        try:
            pred = model.predict(Xsel, index=int(i))
            losses[i] = selection_nmse(ysel, pred)
        except Exception:
            # Invalid/non-finite candidate evaluations are failures, not silently accepted.
            losses[i] = np.inf

    best = float(np.min(losses))
    if not np.isfinite(best):
        raise RuntimeError("No Hall-of-Fame equation produced finite selection predictions")

    threshold = max((1.0 + float(eps)) * best, float(floor))
    eligible = [i for i, loss in enumerate(losses) if loss <= threshold]
    if not eligible:
        raise RuntimeError("No candidate satisfies the pre-registered selection threshold")

    idx = min(eligible, key=lambda i: (int(hof.iloc[i]["complexity"]), losses[i], i))
    return int(idx), float(losses[idx])
