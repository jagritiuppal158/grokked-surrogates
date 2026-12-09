"""Toy run (Person A): main arm (alpha) + loss-matched control (alpha=1), timing, classification, plot.

  python -m src.train.run_toy --eq FeynmanICh18Eq16 --N 64 --alpha 3 --steps 100000 --reps 3 --lr 1e-3 --wd 1e-2
Prints steps/sec and a per-replicate class table; saves toy_curves.png under --root.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.data.srsd_registry import load_registry
from src.infra.config import load_cfg
from src.train.grok_detect import classify_cfg
from src.train.train_job import train_job


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eq", default="FeynmanICh18Eq16"); p.add_argument("--N", type=int, default=64)
    p.add_argument("--noise", type=float, default=0.0); p.add_argument("--reps", type=int, default=3)
    p.add_argument("--alpha", type=float, default=3.0); p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, nargs="+", default=[1e-2],
                   help="one or MORE weight decays; each gets its own replicates inside the same job (free sweep)")
    p.add_argument("--act", default="tanh")
    p.add_argument("--steps", type=int, default=100000); p.add_argument("--root", default="toy_out")
    a = p.parse_args()
    cfg = load_cfg("train")
    spec = {r["srsd_id"]: r for r in load_registry("prereg/srsd_equations_verified.json")}[a.eq]
    reps = list(range(a.reps)) * len(a.wd)                       # same data seeds repeated for every wd
    wds = [w for w in a.wd for _ in range(a.reps)]
    res = {}
    for name, alpha in (("main", a.alpha), ("control", 1.0)):
        t0 = time.time()
        r = train_job(spec, a.N, a.noise, reps, alpha, a.lr, wds, a.act, cfg["width"], cfg["depth"],
                      steps=a.steps, root=a.root, tag="toy")
        dt = time.time() - t0; c = r["curves"]
        print(f"[{name}] alpha={alpha} status={r['status']} {a.steps / dt:.0f} steps/s ({dt:.0f}s)")
        for i in range(len(reps)):
            out = classify_cfg(c["step"], [row[i] for row in c["train"]], [row[i] for row in c["mon"]], cfg)
            print(f"   wd={wds[i]:<6g} rep {reps[i]}: {out['label']:18s} t_fit={out['t_fit']} t_gen={out['t_gen']} final mon NMSE={c['mon'][-1][i]:.2e}")
        res[name] = c
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for axx, (name, c) in zip(ax, res.items()):
            s = np.array(c["step"]) + 1
            axx.loglog(s, np.array(c["train"]), "--"); axx.loglog(s, np.array(c["mon"]), "-")
            axx.set_title(f"{name}: dashed=train, solid=monitor"); axx.set_xlabel("step")
        ax[0].set_ylabel("NMSE"); fig.tight_layout(); fig.savefig(Path(a.root) / "toy_curves.png", dpi=130)
    except ImportError:
        print("matplotlib missing: pip install matplotlib")


if __name__ == "__main__":
    main()
