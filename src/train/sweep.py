""" sweep alpha x wd x replicates for several equations / N, one batched job each.

  python -m src.train.sweep --N 256 1024 --alphas 1 3 10 --wds 0.01 0.03 0.1 --reps 3 --steps 200000 --root /content/sweep

Each (equation, N) is ONE job holding len(alphas)*len(wds)*reps replicates. Finished jobs are skipped and
interrupted jobs resume, so just re-run the same command after a Colab disconnect.
Outputs under --root: jobs/..., sweep_results.csv, and a printed table (counts grok/direct/memorise/never).
alpha=1 is the loss-matched CONTROL arm, so always include 1 in --alphas.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from src.data.srsd_registry import load_registry
from src.infra.config import load_cfg
from src.train.grok_detect import classify_cfg
from src.train.train_job import is_done, job_id, train_job

DEV = ["FeynmanICh18Eq16", "FeynmanIICh8Eq7", "FeynmanIICh34Eq11", "FeynmanIICh37Eq1", "FeynmanBonus1"]
LABELS = ("grok", "direct_generalise", "memorise_only", "never_fit")


def build_grid(alphas, wds, reps):
    rows = [(a, w, r) for a in alphas for w in wds for r in range(reps)]
    return [x[0] for x in rows], [x[1] for x in rows], [x[2] for x in rows]


def summarise(curves, alphas, wds, reps, cfg):
    out = []
    for i in range(len(reps)):
        c = classify_cfg(curves["step"], [r[i] for r in curves["train"]], [r[i] for r in curves["mon"]], cfg)
        out.append(dict(alpha=alphas[i], wd=wds[i], rep=reps[i], label=c["label"], t_fit=c["t_fit"], t_gen=c["t_gen"],
                        final_mon=curves["mon"][-1][i], final_train=curves["train"][-1][i]))
    return out


def print_table(eq, N, rows):
    print(f"\n== {eq}  N={N}   cells = grok/direct/memorise/never   (median final monitor NMSE)")
    for a in sorted({r["alpha"] for r in rows}):
        line = []
        for w in sorted({r["wd"] for r in rows}):
            cell = [r for r in rows if r["alpha"] == a and r["wd"] == w]
            n = [sum(r["label"] == l for r in cell) for l in LABELS]
            line.append(f"wd={w:g}: {'/'.join(map(str, n))} ({np.median([r['final_mon'] for r in cell]):.2f})")
        print(f"  alpha={a:<4g} " + " | ".join(line))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--eqs", nargs="+", default=DEV); p.add_argument("--N", type=int, nargs="+", default=[256])
    p.add_argument("--noise", type=float, default=0.0); p.add_argument("--act", default="tanh")
    p.add_argument("--alphas", type=float, nargs="+", default=[1.0, 3.0, 10.0])
    p.add_argument("--wds", type=float, nargs="+", default=[0.01, 0.03, 0.1])
    p.add_argument("--reps", type=int, default=3); p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--steps", type=int, default=200000); p.add_argument("--root", default="sweep_out")
    p.add_argument("--n_mon", type=int, default=5000)
    a = p.parse_args(argv)
    if 1.0 not in a.alphas:
        print("WARNING: alpha=1 (the control arm) is not in --alphas")
    cfg = load_cfg("train")
    reg = {r["srsd_id"]: r for r in load_registry("prereg/srsd_equations_verified.json")}
    alphas, wds, reps = build_grid(a.alphas, a.wds, a.reps)
    root = Path(a.root); root.mkdir(parents=True, exist_ok=True)
    csv_path = root / "sweep_results.csv"; allrows = []
    for eq in a.eqs:
        for N in a.N:
            jid = job_id(eq, N, a.noise, alphas, a.lr, wds, a.act, "sweep")
            jdir = root / "jobs" / jid
            if is_done(root, jid):
                curves = json.loads((jdir / "curves.json").read_text()); print(f"[skip] {eq} N={N} already done")
            else:
                t0 = time.time()
                r = train_job(reg[eq], N, a.noise, reps, alphas, a.lr, wds, a.act, cfg["width"], cfg["depth"],
                              steps=a.steps, root=root, tag="sweep", n_mon=a.n_mon)
                curves = r["curves"]; print(f"[done] {eq} N={N}: {a.steps / (time.time() - t0):.0f} steps/s, {len(reps)} replicates")
            rows = summarise(curves, alphas, wds, reps, cfg)
            for row in rows:
                row.update(eq=eq, N=N)
            allrows += rows; print_table(eq, N, rows)
            with csv_path.open("w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(allrows[0])); wr.writeheader(); wr.writerows(allrows)
    print(f"\nSaved {csv_path}")
    return allrows


if __name__ == "__main__":
    main()
