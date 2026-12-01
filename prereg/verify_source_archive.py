"""Cross-check extracted SymPy equations against the source repository's NumPy eq_func.

Usage: python -m prereg.verify_source_archive /path/to/srsd-source.zip
"""
from __future__ import annotations
import argparse, ast, json, zipfile, hashlib
from pathlib import Path
import numpy as np
import sympy as sp

CONSTANTS = {
    "GRAVITATIONAL_CONSTANT": 6.67430e-11,
    "GRAVITATIONAL_ACCELERATION": 9.80665,
    "SPEED_OF_LIGHT": 2.99792458e8,
    "ELECTRIC_CONSTANT": 8.854e-12,
    "PLANCK_CONSTANT": 6.626e-34,
    "BOLTZMANN_CONSTANT": 1.380649e-23,
    "BOHR_MAGNETON": 9.2740100783e-24,
    "DIRAC_CONSTANT": 1.054571817e-34,
    "ELECTRON_MASS": 9.10938356e-31,
    "FINE_STRUCTURE_CONSTANT": 7.2973525693e-3,
}

class SourceFunctionTransform(ast.NodeTransformer):
    def visit_Subscript(self, node):
        if isinstance(node.value, ast.Name) and node.value.id == "x" and isinstance(node.slice, ast.Constant):
            return ast.copy_location(ast.Subscript(value=ast.Name(id="X", ctx=ast.Load()),
                slice=ast.Tuple(elts=[ast.Slice(), ast.Constant(node.slice.value)], ctx=ast.Load()), ctx=ast.Load()), node)
        return self.generic_visit(node)
    def visit_Name(self, node):
        if node.id in CONSTANTS:
            return ast.copy_location(ast.Constant(CONSTANTS[node.id]), node)
        return node


def sample(row, rng, n):
    X = np.empty((n, len(row["variables"])), dtype=float)
    for j, d in enumerate(row["distribution"]):
        lo, hi = float(row["lo"][j]), float(row["hi"][j])
        if d in {"log", "log_signed", "log_negative"}:
            v = np.exp(rng.uniform(np.log(lo), np.log(hi), n))
            if d == "log_signed": v *= rng.choice([-1.0, 1.0], n)
            elif d == "log_negative": v = -v
            X[:, j] = v
        elif d in {"uniform", "uniform_signed", "simple_signed", "uniform_negative"}:
            if d == "uniform_signed": X[:, j] = rng.uniform(-max(abs(lo), abs(hi)), max(abs(lo), abs(hi)), n)
            elif d == "simple_signed": X[:, j] = rng.uniform(lo, hi, n) * rng.choice([-1.0, 1.0], n)
            elif d == "uniform_negative": X[:, j] = -rng.uniform(lo, hi, n)
            else: X[:, j] = rng.uniform(lo, hi, n)
        elif d in {"integer", "integer_signed", "integer_negative"}:
            v = rng.integers(int(lo), int(hi), n)
            if d == "integer_signed": v *= rng.choice([-1, 1], n)
            elif d == "integer_negative": v = -v
            X[:, j] = v
        else: raise ValueError(f"Unknown distribution {d}")
    return X


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source_zip")
    p.add_argument("--registry", default="prereg/srsd_equations_verified.json")
    p.add_argument("--out", default="prereg/source_equation_verification.json")
    p.add_argument("--samples", type=int, default=512)
    a = p.parse_args()
    registry = json.loads(Path(a.registry).read_text(encoding="utf-8"))
    with zipfile.ZipFile(a.source_zip) as z:
        source = z.read("srsd-source/srsd-benchmark/datasets/feynman.py").decode("utf-8")
    tree = ast.parse(source)
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    results = []
    for row in registry:
        cls = classes.get(row["srsd_id"])
        if cls is None:
            results.append({"srsd_id": row["srsd_id"], "passed": False, "reason": "class missing from source"})
            continue
        method = next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "eq_func"), None)
        if method is None:
            results.append({"srsd_id": row["srsd_id"], "passed": False, "reason": "eq_func missing"})
            continue
        fn_ast = ast.FunctionDef(name="official_fn", args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="X")], kwonlyargs=[], kw_defaults=[], defaults=[]),
            body=[SourceFunctionTransform().visit(n) for n in method.body if not isinstance(n, ast.Expr) or not isinstance(n.value, ast.Constant)], decorator_list=[])
        module = ast.fix_missing_locations(ast.Module(body=[fn_ast], type_ignores=[]))
        ns = {"np": np, **CONSTANTS}
        try:
            exec(compile(module, "<srsd-source-eq-func>", "exec"), ns)
            source_fn = ns["official_fn"]
            syms = sp.symbols(" ".join(row["variables"]))
            if len(row["variables"]) == 1: syms = (syms,)
            expr = sp.sympify(row["expression"], locals={str(v): v for v in syms})
            symbolic_fn = sp.lambdify(syms, expr, modules="numpy")
            X = sample(row, np.random.default_rng(20261129), a.samples)
            with np.errstate(all="ignore"):
                y_source = np.asarray(source_fn(X), dtype=float).reshape(-1)
                y_symbolic = np.asarray(symbolic_fn(*X.T), dtype=float).reshape(-1)
            finite = np.isfinite(y_source) & np.isfinite(y_symbolic)
            scale = np.maximum(np.maximum(np.abs(y_source), np.abs(y_symbolic)), 1e-300)
            rel = np.abs(y_source-y_symbolic)/scale
            passed = bool(finite.all() and np.max(rel) <= 1e-9)
            results.append({"srsd_id": row["srsd_id"], "passed": passed, "samples": a.samples,
                "max_relative_difference": float(np.max(rel)) if finite.all() else None,
                "finite_fraction": float(finite.mean())})
        except Exception as e:
            results.append({"srsd_id": row["srsd_id"], "passed": False, "reason": f"{type(e).__name__}: {e}"})
    archive_sha=hashlib.sha256(Path(a.source_zip).read_bytes()).hexdigest()
    out = {"source_archive": Path(a.source_zip).name, "source_archive_sha256": archive_sha,
           "source_repository": "https://github.com/omron-sinicx/srsd-benchmark",
           "source_revision": "7d00b45d56250717ac08a256dc9f79b836d61027", "registry": a.registry, "results": results,
           "passed": sum(r["passed"] for r in results), "failed": sum(not r["passed"] for r in results)}
    Path(a.out).write_text(json.dumps(out, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    print(f"Source eq_func parity: {out['passed']}/{len(results)} passed; report: {a.out}")
    if out["failed"]: raise SystemExit(1)

if __name__ == "__main__": main()
