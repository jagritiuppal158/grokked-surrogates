"""SR queue worker for P0, ORACLE, and Person A checkpoint-surrogate conditions.

Run from the repository root, for example:
  python -m src.sr.worker --N 64 --noise 0 --M 500 --reps 0 1 2

The first implementation deliberately defaults to P0 and ORACLE. Add checkpoint
conditions after Person A's surrogate artifact writer is integrated and its filename/schema
is confirmed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import sympy as sp

from src.data.srsd_registry import load_registry
from src.data.research_protocol import make_replicate, query_inputs
from src.infra import store
from src.infra.config import load_cfg
from src.infra.jobs import run_jobs
from src.infra.seeds import seed_from
from src.sr.run_pysr import env_info, run_pysr, settings_hash
from src.sr.select_formula import select_formula
from src.sr.verify_sympy import as_sympy, check_recovery

CONDITIONS = ("P0", "ORACLE", "C_es", "C_pre", "C_grok", "C_post", "C_ctrl")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_path(value) -> Path:
    path = Path(value)
    return path if path.is_absolute() else _repo_root() / path


def verify_selection(selection: dict, expected_hash: str | None = None) -> str:
    supplied_hash = selection.get("sha256")
    payload = {k: v for k, v in selection.items() if k not in {"sha256", "complete"}}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    actual_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if not selection.get("complete") or supplied_hash != actual_hash:
        raise RuntimeError("Equation selection is incomplete or its canonical SHA-256 is invalid")
    if expected_hash and actual_hash != expected_hash:
        raise RuntimeError("Equation selection hash does not match research_data.yaml")
    return actual_hash


def load_research_context(config_name="research_data"):
    cfg = load_cfg(config_name)
    selection_path = _resolve_path(cfg["selection_file"])
    registry_path = _resolve_path(cfg["registry"])
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    selection_hash = verify_selection(selection, cfg.get("selection_sha256"))
    rows = load_registry(registry_path)
    registry = {row["srsd_id"]: row for row in rows}
    missing = set(selection["dev"]) - set(registry)
    if missing:
        raise RuntimeError(f"Development equations absent from verified registry: {sorted(missing)}")
    return cfg, selection, registry, selection_hash


def prepare_training_data(condition, replicate_data, spec, N, noise, rep, M=None,
                          surrogate_path=None, query_fn=query_inputs):
    """Return exactly the SR fitting arrays for one condition.

    Exposed separately so Person C can unit-test leakage boundaries.
    """
    if condition == "P0":
        X = np.asarray(replicate_data["X_train"], dtype=np.float64)
        y = np.asarray(replicate_data["y_train"], dtype=np.float64).reshape(-1)
        return X, y

    if condition in {"ORACLE", "P1*"}:
        if M is None:
            raise ValueError("ORACLE requires an explicit query budget M")
        X = np.asarray(query_fn(spec, N, noise, rep, int(M)), dtype=np.float64)
        y = np.asarray(spec["fn"](X), dtype=np.float64).reshape(-1)
        if y.shape != (len(X),):
            raise ValueError("True equation returned an unexpected ORACLE target shape")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("ORACLE query data contain NaN or Inf")
        return X, y

    if condition not in CONDITIONS:
        raise ValueError(f"Unknown SR condition: {condition}")
    if surrogate_path is None:
        raise ValueError(f"{condition} requires a surrogate artifact")
    with np.load(surrogate_path, allow_pickle=False) as artifact:
        if not {"X", "y"}.issubset(artifact.files):
            raise ValueError(f"Surrogate artifact must contain X and y: {surrogate_path}")
        X = np.asarray(artifact["X"], dtype=np.float64)
        y = np.asarray(artifact["y"], dtype=np.float64).reshape(-1)
    if X.ndim != 2 or X.shape[0] != y.size or X.shape[1] != len(spec["variables"]):
        raise ValueError(f"Invalid surrogate array shapes in {surrogate_path}")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError(f"Surrogate artifact contains NaN or Inf: {surrogate_path}")
    return X, y


def _surrogate_relpaths(eq, N, noise, rep, condition):
    n = f"{noise:g}"
    return [
        f"surrogates/{eq}_N{N}_noise{n}_r{rep}_{condition}.npz",
        f"surrogates/{eq}_N{N}_n{n}_r{rep}_{condition}.npz",
    ]


def _find_surrogate(eq, N, noise, rep, condition):
    for rel in _surrogate_relpaths(eq, N, noise, rep, condition):
        local = store.LOCAL / rel
        if local.is_file():
            return local
        if getattr(store, "REPO", "") and store.get(rel) and local.is_file():
            return local
    raise FileNotFoundError(
        f"No {condition} surrogate artifact found for {eq}, N={N}, noise={noise}, rep={rep}. "
        "Expected X and y arrays in a .npz file. Confirm Person A's filename/schema."
    )


def _save_oracle_artifact(eq, N, noise, rep, X, y):
    rel = f"surrogates/{eq}_N{N}_n{noise:g}_r{rep}_ORACLE.npz"
    path = store.LOCAL / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, X=np.asarray(X, dtype=np.float64), y=np.asarray(y, dtype=np.float64))
    tmp.replace(path)
    if getattr(store, "REPO", ""):
        store.put_many([rel], message=f"Save ORACLE samples: {eq} replicate {rep}")
    return rel


def _candidate_expr(model, index, names):
    row = model.equations_.iloc[int(index)]
    if "sympy_format" in model.equations_.columns:
        candidate = row["sympy_format"]
        if candidate is not None:
            return as_sympy(candidate, names)
    return as_sympy(row["equation"], names)


def run_one(job, context):
    cfg, registry, research_cfg, selection_hash = context
    eq = job["eq"]
    N = int(job["N"])
    noise = float(job["noise"])
    rep = int(job["rep"])
    condition = job["cond"]
    M = job.get("M")
    spec = registry[eq]

    # This creates the common train/selection/clean-monitor splits from C's protocol.
    data = make_replicate(
        spec, N, noise, rep,
        n_mon=int(research_cfg["monitoring_samples"]),
        n_test=int(research_cfg["test_samples"]),
        n_ext=int(research_cfg["extrapolation_samples"]),
        shell=float(research_cfg["extrapolation_shell_fraction"]),
        max_rejection_fraction=float(research_cfg["max_invalid_fraction"]),
        include_locked=False,
    )

    surrogate_path = None
    if condition in {"C_es", "C_pre", "C_grok", "C_post", "C_ctrl"}:
        surrogate_path = _find_surrogate(eq, N, noise, rep, condition)

    X, y = prepare_training_data(
        condition, data, spec, N, noise, rep, M=M, surrogate_path=surrogate_path
    )
    query_digest = None
    oracle_artifact = None
    if condition == "ORACLE":
        query_digest = hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest()
        oracle_artifact = _save_oracle_artifact(eq, N, noise, rep, X, y)

    # One replicate-shared SR seed, independent of condition.
    sr_seed = seed_from(eq, N, noise, rep, "pysr")
    started = time.perf_counter()
    model = run_pysr(X, y, sr_seed, cfg, spec["variables"])
    elapsed = time.perf_counter() - started

    selected_idx, selected_nmse = select_formula(
        model, data["X_sel"], data["y_sel"],
        eps=float(cfg.get("eps", 0.05)),
        floor=float(cfg.get("selection_floor", 1e-10)),
    )
    selected_expr = _candidate_expr(model, selected_idx, spec["variables"])
    selected_recovery = check_recovery(
        spec["fn"], selected_expr, spec["variables"], data["X_mon"],
        y_true=data["yc_mon"],
    )

    hof_recovered = False
    hof_rows = []
    for index, row in model.equations_.iterrows():
        complexity = int(row["complexity"])
        loss = float(row["loss"])
        equation = str(row["equation"])
        hof_rows.append({"complexity": complexity, "loss": loss, "equation": equation})
        try:
            candidate = _candidate_expr(model, index, spec["variables"])
            hof_recovered = hof_recovered or check_recovery(
                spec["fn"], candidate, spec["variables"], data["X_mon"],
                y_true=data["yc_mon"],
            )["structural"]
        except Exception:
            pass

    timeout = float(cfg["timeout"])
    timed_out = elapsed >= 0.95 * timeout
    status = "timeout" if timed_out else "ok"
    # Per protocol, a timed-out run is retained but primary recovery is counted as zero.
    recovered = int(selected_recovery["structural"] and not timed_out)
    exact = int(selected_recovery["exact"] and not timed_out)

    return {
        "status": status,
        "eq": eq,
        "N": N,
        "noise": noise,
        "rep": rep,
        "cond": condition,
        "M": int(M) if M is not None else None,
        "sr_seed": int(sr_seed),
        "recovered": recovered,
        "exact": exact,
        "rec_any": int(hof_recovered),
        "complexity": int(model.equations_.iloc[selected_idx]["complexity"]),
        "equation": str(model.equations_.iloc[selected_idx]["equation"]),
        "sympy": str(selected_expr),
        "selection_nmse": float(selected_nmse),
        "recovery_check": selected_recovery,
        "seconds": round(float(elapsed), 3),
        "pysr_hash": settings_hash(cfg),
        "selection_hash": selection_hash,
        "query_sha256": query_digest,
        "oracle_artifact": oracle_artifact,
        "input_shape": list(X.shape),
        "env": env_info(),
        "hof": hof_rows,
    }


def build_jobs(equations, N, noise, reps, conditions, M=None):
    jobs = []
    for eq in equations:
        for rep in reps:
            for cond in conditions:
                job = {"eq": eq, "N": int(N), "noise": float(noise),
                       "rep": int(rep), "cond": cond}
                if cond != "P0":
                    if M is None:
                        raise ValueError(f"M is required for {cond} jobs")
                    job["M"] = int(M)
                jobs.append(job)
    return jobs


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run deterministic SR jobs")
    parser.add_argument("--config", default="research_data")
    parser.add_argument("--pysr-config", default="pysr")
    parser.add_argument("--equations", nargs="*", default=None)
    parser.add_argument("--N", type=int, required=True)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--reps", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=["P0", "ORACLE"])
    parser.add_argument("--M", type=int, default=None,
                        help="Oracle/query sample count; required except for P0-only runs")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--of", type=int, default=1)
    parser.add_argument("--max-minutes", type=float, default=None)
    args = parser.parse_args(argv)

    research_cfg, selection, registry, selection_hash = load_research_context(args.config)
    pysr_cfg = load_cfg(args.pysr_config)
    equations = args.equations or selection["dev"]
    unknown = set(equations) - set(selection["dev"])
    if unknown:
        raise ValueError(f"Pilot worker accepts development IDs only; got {sorted(unknown)}")
    if args.noise not in research_cfg["noise_levels"]:
        raise ValueError(f"noise must be one of {research_cfg['noise_levels']}")
    if any(c != "P0" for c in args.conditions) and args.M is None:
        raise ValueError("Pass --M for ORACLE and checkpoint-surrogate conditions")

    jobs = build_jobs(equations, args.N, args.noise, args.reps,
                      args.conditions, M=args.M)
    context = (pysr_cfg, registry, research_cfg, selection_hash)
    return run_jobs(
        jobs, lambda job: run_one(job, context),
        worker=(args.worker, args.of), max_minutes=args.max_minutes,
    )


if __name__ == "__main__":
    main()
