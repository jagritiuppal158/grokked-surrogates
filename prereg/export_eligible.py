"""Export a verified registry's property-eligible entries for the seeded draw."""
import argparse, csv, json
from pathlib import Path
import sympy as sp
from src.data.srsd_registry import load_registry, eligible_equations


def main():
    p=argparse.ArgumentParser(); p.add_argument("registry"); p.add_argument("--maxsize",type=int,default=25); p.add_argument("--out",default="prereg/eligible_srsd_equations.csv"); a=p.parse_args()
    all_rows=load_registry(a.registry)
    rows=[r for r in eligible_equations(all_rows,a.maxsize) if r.get("source_eq_func_parity",False)]
    # Avoid duplicate symbolic targets within a tier; keep the first source ID in sorted order.
    unique=[]; seen=set()
    for row in sorted(rows,key=lambda r:(r["tier"],r["srsd_id"])):
        syms=sp.symbols(" ".join(row["variables"]))
        if len(row["variables"])==1: syms=(syms,)
        expr=sp.sympify(row["expression"],locals={str(x):x for x in syms})
        key=(row["tier"],sp.srepr(sp.factor(expr)))
        if key in seen: continue
        seen.add(key); unique.append(row)
    rows=unique
    fields=["srsd_id","tier","eligible","expression","node_count","variables","lo","hi","valid_lo","valid_hi","distribution","source"]
    path=Path(a.out); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for row in rows:
            row=dict(row); row["eligible"]=True
            w.writerow({k:(json.dumps(row[k]) if isinstance(row[k],(list,tuple)) else row[k]) for k in fields})
    print(f"Eligible equations: {len(rows)}; wrote {path}")

if __name__=="__main__": main()
