
"""LU diagnostic (Person A), after Omnigrok (Liu, Michaud, Tegmark 2022).

Take a saved snapshot, multiply ALL its parameters by a scale s, and measure train / monitor NMSE.
Plotted against the weight norm ||s*w||, train loss is expected to look like an 'L' (low for large norms)
and monitor loss like a 'U' (a minimum at some norm w*). Grokking is expected when the init norm sits far
to the right of w* (train loss already low, monitor loss high) and weight decay slowly pulls the norm in.
No training happens here: it only needs the snapshots train_job already saved (use step 0 for the init).
"""
import json
from pathlib import Path

import numpy as np
import torch

from src.train.batched_mlp import BatchedMLP
from src.train.signals import nmse
from src.train.train_job import load_data


@torch.no_grad()
def lu_curve(spec, job_dir, step, scales=None, n_mon=5000, device="cpu", noise=None):
    """Returns dict(scale (S,), norm (S,R), train (S,R), mon (S,R), sel (S,R))."""
    scales = np.logspace(-1, 1, 25) if scales is None else np.asarray(scales, float)
    meta = json.loads((Path(job_dir) / "meta.json").read_text())
    T, _ = load_data(spec, meta["N"], meta["noise"] if noise is None else noise, meta["reps"], device, n_mon)
    state = torch.load(Path(job_dir) / "snaps" / f"step_{step}.pt", map_location=device)
    R = len(meta["reps"])
    m = BatchedMLP(meta["d_in"], meta["width"], meta["depth"], meta["act"], 1.0, seeds=list(range(R)), device=device)
    out = {k: [] for k in ("norm", "train", "mon", "sel")}
    for s in scales:
        m.load_state_dict({k: v.to(device) * float(s) for k, v in state.items()})
        out["norm"].append(m.weight_norm().cpu().numpy())
        out["train"].append(nmse(m(T["Xtr"]), T["ytr"]).cpu().numpy())
        out["mon"].append(nmse(m(T["Xmon"]), T["ymon"]).cpu().numpy())
        out["sel"].append(nmse(m(T["Xsel"]), T["ysel"]).cpu().numpy())
    res = {k: np.array(v) for k, v in out.items()}; res["scale"] = scales
    return res


def u_minimum(curve, r):
    """(scale, norm, monitor NMSE) at the minimum of the monitor curve for replicate r."""
    i = int(np.argmin(curve["mon"][:, r]))
    return float(curve["scale"][i]), float(curve["norm"][i, r]), float(curve["mon"][i, r])
