"""Pick checkpoints from a finished job and turn one into a surrogate (Person A).

Names (from the team guide):
  C_fit  at t_fit            C_pre  log-midpoint of t_fit and t_gen      C_grok at t_gen
  C_post at 10*t_gen (or last step)      C_es  early stopping on the selection split, patience 5% of steps
  C_ctrl closest alpha=1 control checkpoint whose monitor NMSE is within 10% of the grokked run's at C_grok.
Checkpoints are snapshots on a log grid, so every pick is 'nearest snapshot in log-step'.
"""
import json
from pathlib import Path

import numpy as np
import torch

from src.train.batched_mlp import BatchedMLP


def nearest(snaps, t):
    snaps = np.asarray(sorted(snaps), dtype=float)
    return int(snaps[np.argmin(np.abs(np.log1p(snaps) - np.log1p(t)))])


def early_stop_step(steps, sel_nmse, total_steps, patience_frac=0.05):
    """Best selection-NMSE step, stopping once there was no improvement for patience_frac*total_steps."""
    best, best_step = np.inf, int(steps[0])
    for s, v in zip(steps, sel_nmse):
        if v < best:
            best, best_step = v, int(s)
        elif s - best_step > patience_frac * total_steps:
            break
    return best_step


def pick_checkpoints(steps, sel_nmse, snap_steps, t_fit, t_gen, total_steps):
    out = {"C_es": nearest(snap_steps, early_stop_step(steps, sel_nmse, total_steps))}
    if t_fit is not None:
        out["C_fit"] = nearest(snap_steps, t_fit)
    if t_fit is not None and t_gen is not None:
        out["C_pre"] = nearest(snap_steps, float(np.sqrt(t_fit * t_gen)))
        out["C_grok"] = nearest(snap_steps, t_gen)
        out["C_post"] = nearest(snap_steps, min(10 * t_gen, total_steps))
    return out


def match_control(target_mon_nmse, ctrl_steps, ctrl_mon_nmse, snap_steps, tol=0.10):
    """Control snapshot whose monitor NMSE is within tol of the target. None => UNMATCHED (report the count!)."""
    best = None
    for s in snap_steps:
        i = int(np.searchsorted(ctrl_steps, s))
        if i >= len(ctrl_steps) or ctrl_steps[i] != s:
            continue
        err = abs(ctrl_mon_nmse[i] - target_mon_nmse) / max(target_mon_nmse, 1e-30)
        if err <= tol and (best is None or err < best[1]):
            best = (int(s), err)
    return None if best is None else best[0]


def snapshot_steps(job_dir):
    return sorted(int(p.stem.split("_")[1]) for p in (Path(job_dir) / "snaps").glob("step_*.pt"))


def load_surrogate(job_dir, step, r):
    """Raw-units callable f(X_raw)->y_raw for replicate r (index into meta['reps']) at snapshot `step`."""
    meta = json.loads((Path(job_dir) / "meta.json").read_text())
    state = torch.load(Path(job_dir) / "snaps" / f"step_{step}.pt", map_location="cpu")
    m = BatchedMLP(meta["d_in"], meta["width"], meta["depth"], meta["act"], 1.0, seeds=(0,))
    m.load_state_dict({k: v[r:r + 1] for k, v in state.items()})
    st = meta["stats"][r]
    xm, xs = np.array(st["x_mean"]), np.array(st["x_std"])

    def f(X):
        Z = torch.tensor((np.asarray(X, float) - xm) / xs, dtype=torch.float32)
        with torch.no_grad():
            return m(Z)[0].numpy().astype(np.float64) * st["y_std"] + st["y_mean"]
    return f
