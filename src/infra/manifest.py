"""Deterministic experiment manifest and reconciliation utilities."""
from __future__ import annotations
import csv, hashlib, json
from pathlib import Path
from datetime import datetime, timezone

FIELDS = ("job_id", "status", "worker", "created_at", "updated_at", "result_path", "error")


def job_id(job: dict) -> str:
    raw = json.dumps(job, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(raw).hexdigest()[:20]


def write_manifest(rows, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader()
        for row in rows: w.writerow({k: row.get(k, "") for k in FIELDS})
    tmp.replace(path)
    return path


def reconcile(expected_jobs, result_dir):
    result_dir = Path(result_dir)
    rows = []
    for job in expected_jobs:
        jid = job_id(job); result = result_dir / f"{jid}.json"; error = result_dir / f"{jid}.err.json"
        status = "completed" if result.exists() else "failed" if error.exists() else "pending"
        rows.append({"job_id": jid, "status": status, "result_path": str(result) if result.exists() else ""})
    return rows
