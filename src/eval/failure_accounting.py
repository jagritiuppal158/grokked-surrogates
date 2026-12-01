"""One row per planned job; failures remain in the denominator."""
import csv
from pathlib import Path
STATUSES={"completed","diverged_never_fit","memorise_only","never_grokked","control_unmatched","sr_timeout","sr_crash","nonfinite_predictions","pending"}


def write_failure_ledger(rows, path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fields=["job_id","equation_id","replicate","condition","status","recovered","reason"]
    seen=set()
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for row in rows:
            if row["status"] not in STATUSES: raise ValueError(f"Unknown status: {row['status']}")
            if row["job_id"] in seen: raise ValueError(f"Duplicate job_id: {row['job_id']}")
            seen.add(row["job_id"])
            r=dict(row)
            if r["status"] in {"sr_timeout","sr_crash","nonfinite_predictions"}: r["recovered"]=0
            if r.get("recovered") not in (0,1,None): raise ValueError("recovered must be 0, 1 or None")
            w.writerow({k:r.get(k,"") for k in fields})
    return path
