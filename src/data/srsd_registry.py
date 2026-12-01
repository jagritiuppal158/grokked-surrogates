"""Load a provenance-backed SRSD-Feynman registry; never infer missing metadata."""
import csv, json
from pathlib import Path
import sympy as sp

REQUIRED={"srsd_id","tier","expression","variables","lo","hi","valid_lo","valid_hi","distribution","source"}
TIERS={"easy","medium","hard"}


def load_registry(path):
    path=Path(path)
    if path.suffix.lower()==".json": rows=json.loads(path.read_text(encoding="utf-8"))
    else:
        with path.open(newline="",encoding="utf-8") as f: rows=list(csv.DictReader(f))
    if not isinstance(rows,list): raise ValueError("Registry must be a list of equation objects")
    seen=set(); checked=[]
    for row in rows:
        missing=REQUIRED-set(row)
        if missing: raise ValueError(f"{row.get('srsd_id','<unknown>')}: missing {sorted(missing)}")
        eid=str(row["srsd_id"])
        if eid in seen: raise ValueError(f"Duplicate SRSD ID: {eid}")
        seen.add(eid)
        tier=str(row["tier"]).lower()
        if tier not in TIERS: raise ValueError(f"{eid}: invalid tier {tier}")
        vars_=row["variables"] if isinstance(row["variables"],list) else json.loads(row["variables"])
        arrays={}
        for k in ("lo","hi","valid_lo","valid_hi","distribution"):
            arrays[k]=row[k] if isinstance(row[k],list) else json.loads(row[k])
        d=len(vars_)
        if not 2<=d<=5: raise ValueError(f"{eid}: primary benchmark requires 2–5 inputs")
        if any(len(v)!=d for v in arrays.values()): raise ValueError(f"{eid}: metadata dimension mismatch")
        if any(float(a)>=float(b) for a,b in zip(arrays["lo"],arrays["hi"])): raise ValueError(f"{eid}: invalid sampling range")
        supported={"uniform","log","log_signed","log_negative","uniform_signed","simple_signed","uniform_negative","integer","integer_signed","integer_negative"}
        if any(x not in supported for x in arrays["distribution"]): raise ValueError(f"{eid}: unsupported distribution")
        if any(x in {"log","log_signed","log_negative"} and float(a)<=0 for x,a in zip(arrays["distribution"],arrays["lo"])): raise ValueError(f"{eid}: log-uniform magnitude lower bound must be positive")
        syms=sp.symbols(vars_); expr=sp.sympify(row["expression"],locals={str(s):s for s in syms})
        nodes=sum(1 for _ in sp.preorder_traversal(expr))
        row=dict(row); row.update(arrays); row["dist"]=arrays["distribution"]; row["variables"]=vars_; row["tier"]=tier; row["node_count_computed"]=nodes
        if row.get("node_count") not in (None,"") and int(row["node_count"])!=nodes: raise ValueError(f"{eid}: declared node_count does not match SymPy count ({nodes})")
        row["node_count"]=nodes
        _fn=sp.lambdify(syms,expr,modules="numpy")
        row["fn"]=lambda X, _fn=_fn: _fn(*X.T)
        if not str(row["source"]).strip(): raise ValueError(f"{eid}: source provenance is required")
        checked.append(row)
    return checked


def shell_feasible(row, shell=0.5, n_probe=4096, seed=0):
    """Domain-only numerical check that a finite point exists in the clipped shell."""
    import numpy as np
    lo=np.asarray(row["lo"],float); hi=np.asarray(row["hi"],float)
    vlo=np.asarray(row["valid_lo"],float); vhi=np.asarray(row["valid_hi"],float)
    dist=row["distribution"]
    a=lo-shell*(hi-lo); b=hi+shell*(hi-lo)
    for j,d in enumerate(dist):
        if d in {"log","log_signed","log_negative"}:
            a[j]=lo[j]/(1.0+shell); b[j]=hi[j]*(1.0+shell)
        if d in {"log","uniform"}: a[j]=max(a[j],vlo[j]); b[j]=min(b[j],vhi[j])
    if np.any(a>=b): return False
    rng=np.random.default_rng(seed); X=np.empty((n_probe,len(lo)))
    for j,d in enumerate(dist):
        if d in {"log","log_signed","log_negative"}:
            if a[j]<=0 or b[j]<=0: return False
            mag=np.exp(rng.uniform(np.log(a[j]),np.log(b[j]),n_probe))
            if d=="log_signed": mag*=rng.choice(np.array([-1.0,1.0]),n_probe)
            elif d=="log_negative": mag=-mag
            X[:,j]=mag
        elif d=="uniform_signed":
            bound=max(abs(a[j]),abs(b[j])); X[:,j]=rng.uniform(-bound,bound,n_probe)
        elif d=="simple_signed":
            raw=rng.uniform(a[j],b[j],n_probe); X[:,j]=raw*rng.choice(np.array([-1.0,1.0]),n_probe)
        elif d=="uniform_negative": X[:,j]=-rng.uniform(a[j],b[j],n_probe)
        elif d=="integer": X[:,j]=rng.integers(int(a[j]),int(b[j]),n_probe)
        elif d=="integer_signed": X[:,j]=rng.integers(int(a[j]),int(b[j]),n_probe)*rng.choice(np.array([-1.0,1.0]),n_probe)
        elif d=="integer_negative": X[:,j]=-rng.integers(int(a[j]),int(b[j]),n_probe)
        else: X[:,j]=rng.uniform(a[j],b[j],n_probe)
    inside_cols=[]
    for j,d in enumerate(dist):
        if d in {"log_signed", "integer_signed"} or (d=="simple_signed" and lo[j]>=0):
            inside_cols.append((np.abs(X[:,j])>=lo[j]) & (np.abs(X[:,j])<=hi[j]))
        elif d in {"log_negative", "uniform_negative", "integer_negative"}:
            inside_cols.append((-X[:,j]>=lo[j]) & (-X[:,j]<=hi[j]))
        else: inside_cols.append((X[:,j]>=lo[j]) & (X[:,j]<=hi[j]))
    outside=~np.column_stack(inside_cols).all(axis=1)
    try: y=np.asarray(row["fn"](X),float).reshape(-1)
    except Exception: return False
    finite=np.isfinite(y)
    shell_points=int(outside.sum())
    return bool(shell_points>0 and np.any(outside & finite) and (np.sum(outside & ~finite)/shell_points)<=0.01)


def eligible_equations(rows, maxsize=25):
    """Property-only eligibility: input count, tree size and shell feasibility."""
    return [r for r in rows if 2<=len(r["variables"])<=5 and r["node_count"]<=maxsize and shell_feasible(r)]
