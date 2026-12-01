"""Freeze-gated final evaluation of stored symbolic formulas."""
import json, os
from pathlib import Path
import numpy as np
import sympy as sp
from src.data.research_protocol import final_eval_data, make_replicate
from src.data.srsd_registry import load_registry
from src.eval.metrics import nmse, finite_fraction


def predict_formula(expression, variable_names, X):
    symbols=sp.symbols(variable_names)
    expr=sp.sympify(expression,locals={str(s):s for s in symbols})
    fn=sp.lambdify(symbols,expr,modules="numpy")
    with np.errstate(all="ignore"):
        pred=np.asarray(fn(*np.asarray(X).T),dtype=float)
        pred=np.broadcast_to(pred,np.asarray(X).shape[:1])
    return pred


def evaluate_result(result, dataset, variable_names):
    # Explicit gate before even obtaining locked arrays.
    locked=final_eval_data(dataset)
    pred_test=predict_formula(result["sympy"],variable_names,locked["X_test"])
    pred_ext=predict_formula(result["sympy"],variable_names,locked["X_ext"])
    return {"test_nmse":nmse(locked["yc_test"],pred_test),"ext_nmse":nmse(locked["yc_ext"],pred_ext),"finite_test":finite_fraction(pred_test),"finite_ext":finite_fraction(pred_ext)}


def evaluate_json(result_path, registry_path, variable_names, output_path):
    if os.environ.get("ANALYSIS_FREEZE")!="1": raise RuntimeError("Set ANALYSIS_FREEZE=1 only after the analysis freeze")
    result=json.loads(Path(result_path).read_text())
    eq=result.get("eq",result.get("equation_id")); registry={r["srsd_id"]:r for r in load_registry(registry_path)}
    if eq not in registry: raise KeyError(f"Equation {eq!r} is absent from the verified registry")
    data=make_replicate(registry[eq],int(result["N"]),float(result["noise"]),int(result["rep"]),include_locked=True)
    metrics=evaluate_result(result,data,variable_names)
    Path(output_path).write_text(json.dumps({**result,**metrics},indent=2)+"\n")
    return metrics
