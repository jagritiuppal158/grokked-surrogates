"""Operational grokking classifier
Input: eval steps + train/monitor NMSE curves of ONE run.
Output: t_fit, t_gen and one of  grok | direct_generalise | memorise_only | never_fit.
All thresholds come from configs/train.yaml (tau_fit, R, k, gap) - never hardcode them in callers.
"""
import itertools
import numpy as np


def first_held(steps, ok, k):
    """First step from which `ok` stays True for k consecutive evals (a single lucky dip does not count)."""
    ok = np.asarray(ok, dtype=bool)
    if len(ok) < k:
        return None
    run = np.convolve(ok.astype(int), np.ones(k, dtype=int), mode="valid")  # run[i] = #True in ok[i:i+k]
    hit = np.flatnonzero(run == k)
    return None if len(hit) == 0 else int(hit[0])


def classify(steps, train_nmse, mon_nmse, tau_fit=1e-4, k=5, R=10.0, gap=0.05):
    steps = np.asarray(steps, dtype=float)
    tr = np.asarray(train_nmse, dtype=float)
    mo = np.asarray(mon_nmse, dtype=float)
    i_fit = first_held(steps, tr <= tau_fit, k)             # memorised the training set
    i_gen = first_held(steps, mo <= 10 * tau_fit, k)        # generalises on monitoring set
    out = dict(t_fit=None, t_gen=None, ratio=None, mon_at_fit=None, label="never_fit")
    if i_fit is None:
        return out
    out["t_fit"] = float(steps[i_fit]); out["mon_at_fit"] = float(mo[i_fit])
    if i_gen is None:
        out["label"] = "memorise_only"
        return out
    out["t_gen"] = float(steps[i_gen])
    out["ratio"] = out["t_gen"] / max(out["t_fit"], 1.0)
    delayed = out["ratio"] >= R and out["mon_at_fit"] >= gap
    out["label"] = "grok" if delayed else "direct_generalise"
    return out


def sensitivity(steps, train_nmse, mon_nmse, taus=(1e-3, 1e-4, 1e-5), ks=(3, 5, 10), Rs=(5, 10, 20), gaps=(0.02, 0.05, 0.1)):
    """Re-classify under a grid of thresholds: how fragile is the 'grok' label? Returns {params: label}."""
    return {(t, k, R, g): classify(steps, train_nmse, mon_nmse, t, k, R, g)["label"]
            for t, k, R, g in itertools.product(taus, ks, Rs, gaps)}


def classify_cfg(steps, train_nmse, mon_nmse, cfg):
    return classify(steps, train_nmse, mon_nmse, cfg["tau_fit"], cfg["k"], cfg["R"], cfg["gap"])
