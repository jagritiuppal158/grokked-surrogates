"""Guide-aligned, deterministic five-way research data protocol.

The SRSD registry is deliberately external: no source equation metadata is fabricated.
Equation specs must provide fn, variables, lo, hi, valid_lo, valid_hi, dist,
expression, tier, srsd_id and node_count.
"""
from __future__ import annotations
import hashlib, json, os
import numpy as np
from src.infra.seeds import seed_from

LOCKED = ("X_test", "yc_test", "X_ext", "yc_ext")
NOISE_LEVELS = (0.0, 0.01, 0.05)


def _rng(eq, N, noise, rep, split):
    return np.random.default_rng(seed_from(eq, N, noise, rep, split))


def _sample(spec, rng, n):
    lo, hi = np.asarray(spec["lo"], float), np.asarray(spec["hi"], float)
    dist = spec.get("dist", ["uniform"] * len(lo))
    out = np.empty((n, len(lo)), dtype=float)
    for j, d in enumerate(dist):
        if d == "uniform": out[:, j] = rng.uniform(lo[j], hi[j], n)
        elif d == "log":
            if lo[j] <= 0 or hi[j] <= 0: raise ValueError("Log-uniform bounds must be positive")
            out[:, j] = np.exp(rng.uniform(np.log(lo[j]), np.log(hi[j]), n))
        elif d == "log_signed":
            if lo[j] <= 0 or hi[j] <= 0: raise ValueError("Signed log-uniform magnitude bounds must be positive")
            magnitude = np.exp(rng.uniform(np.log(lo[j]), np.log(hi[j]), n))
            out[:, j] = magnitude * rng.choice(np.array([-1.0, 1.0]), size=n)
        elif d == "log_negative":
            if lo[j] <= 0 or hi[j] <= 0: raise ValueError("Negative log-uniform magnitude bounds must be positive")
            out[:, j] = -np.exp(rng.uniform(np.log(lo[j]), np.log(hi[j]), n))
        elif d == "uniform_signed":
            bound = max(abs(lo[j]), abs(hi[j]))
            out[:, j] = rng.uniform(-bound, bound, n)
        elif d == "simple_signed":
            raw = rng.uniform(lo[j], hi[j], n)
            out[:, j] = raw * rng.choice(np.array([-1.0, 1.0]), size=n)
        elif d == "uniform_negative":
            out[:, j] = -rng.uniform(lo[j], hi[j], n)
        elif d == "integer":
            out[:, j] = rng.integers(int(lo[j]), int(hi[j]), n)
        elif d == "integer_signed":
            out[:, j] = rng.integers(int(lo[j]), int(hi[j]), n) * rng.choice(np.array([-1.0, 1.0]), size=n)
        elif d == "integer_negative":
            out[:, j] = -rng.integers(int(lo[j]), int(hi[j]), n)
        else: raise ValueError(f"Unsupported sampling distribution {d!r}")
    return out


def _evaluate(spec, X):
    with np.errstate(all="ignore"):
        y = np.asarray(spec["fn"](X), dtype=float).reshape(-1)
    if len(y) != len(X): raise ValueError("Equation output length mismatch")
    return y


def _valid_mask(spec, X):
    vlo = np.asarray(spec.get("valid_lo", [-np.inf] * X.shape[1]), float)
    vhi = np.asarray(spec.get("valid_hi", [np.inf] * X.shape[1]), float)
    inside = np.all((X >= vlo) & (X <= vhi), axis=1)
    return inside & np.isfinite(X).all(axis=1) & np.isfinite(_evaluate(spec, X))


def _draw_valid(spec, rng, n, max_rejection_fraction=0.01, batch_factor=4):
    chunks=[]; got=0; attempted=0; rejected=0
    while got < n:
        batch=max(256, (n-got)*batch_factor)
        X=_sample(spec, rng, batch); ok=_valid_mask(spec, X)
        attempted += batch; rejected += int((~ok).sum())
        if attempted and rejected/attempted > max_rejection_fraction:
            raise ValueError(f"Invalid-sample rate {rejected/attempted:.3%} exceeds limit {max_rejection_fraction:.3%}")
        if ok.any(): chunks.append(X[ok]); got += int(ok.sum())
    return np.concatenate(chunks, axis=0)[:n], rejected, attempted


def _shell(spec, rng, n, shell=0.5, max_rejection_fraction=0.01):
    lo, hi=np.asarray(spec["lo"],float), np.asarray(spec["hi"],float)
    vlo=np.asarray(spec.get("valid_lo",[-np.inf]*len(lo)),float)
    vhi=np.asarray(spec.get("valid_hi",[np.inf]*len(lo)),float)
    a=lo-shell*(hi-lo); b=hi+shell*(hi-lo)
    for j,d in enumerate(spec.get("dist", ["uniform"] * len(lo))):
        if d in {"log", "log_signed", "log_negative"}:
            a[j]=lo[j]/(1.0+shell); b[j]=hi[j]*(1.0+shell)
        if d in {"log", "uniform", "integer"}: a[j]=max(a[j],vlo[j]); b[j]=min(b[j],vhi[j])
    if np.any(a >= b): raise ValueError("No non-empty extrapolation shell after valid-domain clipping")
    chunks=[]; got=attempted=rejected=0
    shell_spec = dict(spec, lo=a.tolist(), hi=b.tolist())
    while got<n:
        batch=max(512,(n-got)*5); X=_sample(shell_spec, rng, batch)
        inside_cols=[]
        for j,d in enumerate(spec.get("dist", ["uniform"] * len(lo))):
            if d in {"log_signed", "integer_signed", "uniform_signed"} or d == "simple_signed":
                inside_cols.append((np.abs(X[:,j])>=lo[j]) & (np.abs(X[:,j])<=hi[j]))
            elif d in {"log_negative", "uniform_negative", "integer_negative"}:
                inside_cols.append((-X[:,j]>=lo[j]) & (-X[:,j]<=hi[j]))
            else: inside_cols.append((X[:,j]>=lo[j]) & (X[:,j]<=hi[j]))
        outside=~np.column_stack(inside_cols).all(axis=1)
        valid=_valid_mask(spec,X); ok=outside & valid; attempted += int(outside.sum()); rejected += int((outside & ~valid).sum())
        if attempted and rejected/attempted > max_rejection_fraction: raise ValueError("Extrapolation-shell rejection limit exceeded")
        if ok.any(): chunks.append(X[ok]); got += int(ok.sum())
    return np.concatenate(chunks)[:n], rejected, attempted


def make_replicate(spec, N, noise, rep, n_mon=5000, n_test=5000, n_ext=2000, shell=0.5,
                   max_rejection_fraction=0.01, include_locked=False):
    """Create train/selection/monitor splits; materialize test/extrapolation only after freeze.

    `include_locked=True` is reserved for final evaluation after ANALYSIS_FREEZE=1.
    """
    if noise not in NOISE_LEVELS: raise ValueError(f"noise must be one of {NOISE_LEVELS}")
    if N < 1 or rep < 0: raise ValueError("N must be positive and replicate non-negative")
    if include_locked and os.environ.get("ANALYSIS_FREEZE") != "1":
        raise RuntimeError("Locked test/extrapolation data cannot be generated before ANALYSIS_FREEZE=1")
    eq=str(spec["srsd_id"]); out={}; rejected={}
    sizes={"train":int(N),"sel":max(16,int(N)//4),"mon":int(n_mon),"test":int(n_test),"ext":int(n_ext)}
    for name,n in (("train",sizes["train"]),("sel",sizes["sel"]),("mon",sizes["mon"])):
        X,r,a=_draw_valid(spec,_rng(eq,N,noise,rep,name),n,max_rejection_fraction)
        out["X_"+name]=X; out["yc_"+name]=_evaluate(spec,X); rejected[name]={"rejected":r,"attempted":a}
    if include_locked:
        X,r,a=_draw_valid(spec,_rng(eq,N,noise,rep,"test"),sizes["test"],max_rejection_fraction)
        out["X_test"]=X; out["yc_test"]=_evaluate(spec,X); rejected["test"]={"rejected":r,"attempted":a}
        X,r,a=_shell(spec,_rng(eq,N,noise,rep,"ext"),sizes["ext"],shell,max_rejection_fraction)
        out["X_ext"]=X; out["yc_ext"]=_evaluate(spec,X); rejected["ext"]={"rejected":r,"attempted":a}
    sigma=float(noise*np.std(out["yc_train"]))
    rng_noise=_rng(eq,N,noise,rep,"noise")
    for name in ("train","sel"):
        out["y_"+name]=out["yc_"+name]+sigma*rng_noise.standard_normal(len(out["yc_"+name]))
    out["x_mean"]=out["X_train"].mean(0); out["x_std"]=out["X_train"].std(0)+1e-12
    out["y_mean"]=float(out["y_train"].mean()); out["y_std"]=float(out["y_train"].std()+1e-12)
    out["metadata"]={"equation_id":eq,"N":N,"noise":noise,"rep":rep,"sizes":sizes,
        "noise_sigma":sigma,"rejection":rejected,"protocol":"guide_v1",
        "locked_splits_materialized":bool(include_locked)}
    return out

def visible(data): return {k:v for k,v in data.items() if k not in LOCKED}


def final_eval_data(data):
    if os.environ.get("ANALYSIS_FREEZE") != "1": raise RuntimeError("Test/extrapolation data are locked until ANALYSIS_FREEZE=1")
    return {k:data[k] for k in LOCKED}


def data_hash(data):
    h=hashlib.sha256()
    for k in sorted(data):
        if isinstance(data[k],np.ndarray): h.update(k.encode()); h.update(np.ascontiguousarray(data[k]).tobytes())
    return h.hexdigest()


def save_replicate(data, output_dir, prefix):
    """Persist numeric arrays as NPZ and metadata/hash as JSON sidecar."""
    from pathlib import Path
    import json
    output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    arrays={k:v for k,v in data.items() if isinstance(v,np.ndarray) and k not in LOCKED}
    npz=output_dir/f"{prefix}.npz"; np.savez_compressed(npz,**arrays)
    digest=hashlib.sha256(npz.read_bytes()).hexdigest()
    manifest={"prefix":prefix,"sha256":digest,"data_hash":data_hash({k:v for k,v in data.items() if k not in LOCKED}),
        "metadata":data.get("metadata",{}),"arrays":{k:list(v.shape) for k,v in arrays.items()},
        "locked_test_and_extrapolation_persisted":False,
        "locked_splits_policy":"regenerate only after ANALYSIS_FREEZE=1"}
    sidecar=output_dir/f"{prefix}.json"; tmp=sidecar.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n",encoding="utf-8"); tmp.replace(sidecar)
    return npz,sidecar


# Shared SR query interface (Person A and B use the same function).
"""Code to add to src/data/research_protocol.py for shared SR query inputs."""

def query_inputs(spec, N, noise, rep, M, max_rejection_fraction=0.01):
    """Generate the single deterministic query array shared by ORACLE and checkpoints.

    This deliberately reuses research_protocol's private sampling and seed helpers so
    query distributions, validity filtering, and seed derivation match the research data
    protocol. Keep this helper in research_protocol.py so Person A and B import the same
    implementation.
    """
    if not isinstance(M, int) or isinstance(M, bool) or M <= 0:
        raise ValueError("M must be a positive integer")
    eq = str(spec["srsd_id"])
    rng = _rng(eq, N, noise, rep, "query")
    X, rejected, attempted = _draw_valid(
        spec, rng, M, max_rejection_fraction=max_rejection_fraction
    )
    return np.asarray(X, dtype=np.float64)
