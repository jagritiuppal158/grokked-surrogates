"""Verify a registered equation against an official source sample file.

Expected NPZ fields: X and y. The source file itself and its hash should be recorded
in the equation registry's provenance metadata.
"""
import hashlib
from pathlib import Path
import numpy as np


def verify_equation_sample(spec, npz_path, rtol=1e-7, atol=1e-9):
    path=Path(npz_path); raw=path.read_bytes(); digest=hashlib.sha256(raw).hexdigest()
    with np.load(path,allow_pickle=False) as d:
        if not {"X","y"}.issubset(d.files): raise ValueError("Reference NPZ must contain X and y")
        X=np.asarray(d["X"],float); y=np.asarray(d["y"],float).reshape(-1)
    pred=np.asarray(spec["fn"](X),float).reshape(-1)
    if pred.shape!=y.shape: raise ValueError("Equation output shape differs from official target")
    if not np.allclose(pred,y,rtol=rtol,atol=atol,equal_nan=False):
        err=float(np.max(np.abs(pred-y)))
        raise ValueError(f"Equation does not reproduce source targets (max abs error {err:g})")
    return {"source_file":path.name,"source_sha256":digest,"n":len(y),"verified":True}
