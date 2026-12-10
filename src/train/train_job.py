"""Resumable full-batch training of R replicates of one (equation, N, noise, alpha) job (Person A).

Design rules
  * Full-batch AdamW => training is deterministic, so a resumed run reproduces an uninterrupted one.
  * Checkpoints are written atomically (temp file + os.replace): a kill mid-save never corrupts the old one.
  * Eval/snapshot steps are log-spaced; snapshots let us pick C_fit / C_pre / C_grok / C_post later.
  * Replicate r has its own data (rep index) and its own init seed; alpha only rescales the init.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from src.data.research_protocol import make_replicate
from src.infra.seeds import seed_from
from src.train.batched_mlp import BatchedMLP, standardise
from src.train.signals import effective_rank, nmse


def _fmt(x):
    """Scalar -> '0.001'; per-replicate list -> 'v<hash>' so job ids stay short but unique."""
    if np.ndim(x) == 0:
        return f"{float(x):g}"
    import hashlib
    return "v" + hashlib.sha1(json.dumps([float(v) for v in x]).encode()).hexdigest()[:6]


def job_id(eq, N, noise, alpha, lr, wd, act, tag=""):
    return f"{eq}_N{N}_n{noise:g}_a{_fmt(alpha)}_lr{_fmt(lr)}_wd{_fmt(wd)}_{act}{('_' + tag) if tag else ''}"


class BatchedAdamW:
    """AdamW where every replicate (dim 0 of each parameter) has its OWN lr and weight decay.

    Same maths as torch.optim.AdamW (decoupled decay applied first, bias-corrected moments), so one job can
    sweep many (lr, wd) values as extra replicates for almost no extra time.
    """

    def __init__(self, params, lr, wd, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params); self.b1, self.b2, self.eps = betas[0], betas[1], eps
        R = self.params[0].shape[0]; dev = self.params[0].device
        self.lr = torch.as_tensor(np.broadcast_to(np.asarray(lr, float), (R,)).copy(), dtype=torch.float32, device=dev)
        self.wd = torch.as_tensor(np.broadcast_to(np.asarray(wd, float), (R,)).copy(), dtype=torch.float32, device=dev)
        self.m = [torch.zeros_like(p) for p in self.params]; self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, m, v in zip(self.params, self.m, self.v):
            sh = (-1,) + (1,) * (p.dim() - 1)
            lr, wd = self.lr.view(sh), self.wd.view(sh)
            p.mul_(1 - lr * wd)
            m.mul_(self.b1).add_(p.grad, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(p.grad, p.grad, value=1 - self.b2)
            p.addcdiv_(-lr * m / c1, (v / c2).sqrt().add_(self.eps))

    def state_dict(self):
        return {"m": self.m, "v": self.v, "t": self.t}

    def load_state_dict(self, s):
        for a, b in zip(self.m, s["m"]): a.copy_(b)
        for a, b in zip(self.v, s["v"]): a.copy_(b)
        self.t = s["t"]


def load_data(spec, N, noise, reps, device="cpu", n_mon=5000):
    """Stack the datasets of several replicates into tensors (R,n,d). Standardise with TRAIN stats only."""
    parts = {k: [] for k in ("Xtr", "ytr", "Xsel", "ysel", "Xmon", "ymon")}
    stats = []
    cache = {}                       # repeated rep ids (e.g. a wd sweep on the same data) are built once
    for r in reps:
        if r not in cache:
            cache[r] = make_replicate(spec, N, noise, r, n_mon=n_mon)
        d = cache[r]
        Xs, ys, st = standardise(d["X_train"], d["y_train"])
        f = lambda X: (np.asarray(X, float) - st["x_mean"]) / st["x_std"]
        g = lambda y: (np.asarray(y, float) - st["y_mean"]) / st["y_std"]
        for k, v in (("Xtr", Xs), ("ytr", ys), ("Xsel", f(d["X_sel"])), ("ysel", g(d["y_sel"])),
                     ("Xmon", f(d["X_mon"])), ("ymon", g(d["yc_mon"]))):    # monitor uses CLEAN targets
            parts[k].append(v)
        stats.append({k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in st.items()})
    T = {k: torch.tensor(np.stack(v), dtype=torch.float32, device=device) for k, v in parts.items()}
    return T, stats


def log_steps(total, n):
    s = np.unique(np.round(np.logspace(0, np.log10(max(total, 2)), n)).astype(int))
    return sorted(set(s.tolist()) | {0, int(total)})


def _atomic_save(obj, path):
    path = Path(path); tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train_job(spec, N, noise, reps, alpha, lr, wd, act="tanh", width=128, depth=3, steps=10000,
              n_eval=300, n_snaps=40, ckpt_minutes=10.0, ckpt_every=None, stop_at=None,
              root=None, device=None, save_snaps=True, n_mon=5000, tag=""):
    """Returns dict(status in {done, interrupted}, job_dir, curves, resumed_from)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    eq = str(spec["srsd_id"])
    if root is None:
        from src.infra import store
        root = store.LOCAL
    jid = job_id(eq, N, noise, alpha, lr, wd, act, tag)
    jdir = Path(root) / "jobs" / jid; (jdir / "snaps").mkdir(parents=True, exist_ok=True)

    T, stats = load_data(spec, N, noise, reps, device, n_mon)
    seeds = [seed_from(eq, N, noise, r, "init") for r in reps]       # same seed for main and control arm
    model = BatchedMLP(T["Xtr"].shape[-1], width, depth, act, alpha, seeds, device)
    for name, v in (("alpha", alpha), ("lr", lr), ("wd", wd)):
        if np.ndim(v) and len(v) != len(reps):
            raise ValueError(f"{name} must be a scalar or have one value per replicate ({len(reps)})")
    opt = BatchedAdamW(model.parameters(), lr, wd)
    eval_steps = set(log_steps(steps, n_eval))
    snap_steps = set(log_steps(steps, n_snaps)) & eval_steps | {steps}
    keys = ("step", "train", "mon", "sel", "wnorm", "erank")
    curves = {k: [] for k in keys}
    t, resumed_from = 0, None

    ck = jdir / "ckpt.pt"
    if ck.is_file():
        s = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
        t, curves, resumed_from = s["t"], s["curves"], s["t"]

    def save_ckpt():
        _atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "t": t, "curves": curves}, ck)

    (jdir / "meta.json").write_text(json.dumps(dict(
        job_id=jid, eq=eq, N=N, noise=noise, reps=list(reps), alpha=np.broadcast_to(np.asarray(alpha, float), (len(reps),)).tolist(), lr=np.broadcast_to(np.asarray(lr, float), (len(reps),)).tolist(),
        wd=np.broadcast_to(np.asarray(wd, float), (len(reps),)).tolist(), act=act,
        width=width, depth=depth, steps=steps, seeds=seeds, stats=stats, d_in=int(T["Xtr"].shape[-1])), indent=1))

    last_ck = time.time()
    while True:
        if t in eval_steps and (not curves["step"] or t > curves["step"][-1]):
            with torch.no_grad():
                row = dict(step=t, train=nmse(model(T["Xtr"]), T["ytr"]), mon=nmse(model(T["Xmon"]), T["ymon"]),
                           sel=nmse(model(T["Xsel"]), T["ysel"]), wnorm=model.weight_norm(), erank=effective_rank(model))
            for k in keys:
                curves[k].append(row[k] if k == "step" else [float(v) for v in row[k].cpu()])
            if save_snaps and t in snap_steps:
                _atomic_save(model.state_dict(), jdir / "snaps" / f"step_{t}.pt")
        if t >= steps:
            break
        due = (ckpt_every and t > 0 and t % ckpt_every == 0) or (time.time() - last_ck) > ckpt_minutes * 60
        if due:
            save_ckpt(); last_ck = time.time()
        if stop_at is not None and t >= stop_at:
            save_ckpt()
            return dict(status="interrupted", job_dir=str(jdir), curves=curves, resumed_from=resumed_from)
        opt.zero_grad(set_to_none=True)
        loss = ((model(T["Xtr"]) - T["ytr"]) ** 2).mean(1).sum()      # sum of per-replicate MSEs => independent
        loss.backward(); opt.step(); t += 1

    save_ckpt()
    (jdir / "curves.json").write_text(json.dumps(curves))
    (jdir / "DONE").write_text("ok")
    return dict(status="done", job_dir=str(jdir), curves=curves, resumed_from=resumed_from)


def is_done(root, jid):
    return (Path(root) / "jobs" / jid / "DONE").is_file()
