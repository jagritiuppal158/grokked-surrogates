"""Deterministic, resumable SR job runner using the shared store interface."""
from __future__ import annotations

import time
import traceback
from pathlib import Path

from src.infra import store
from src.infra.manifest import job_id


def _completed_result_exists(jid: str) -> bool:
    """Check local cache, then the remote store if configured. Error files never count as done."""
    rel = f"results/{jid}.json"
    local = store.LOCAL / rel
    if local.is_file():
        return True
    if getattr(store, "REPO", ""):
        found = store.get(rel)
        return bool(found and local.is_file())
    return False


def run_jobs(jobs, fn, worker=(0, 1), flush_every=5, max_minutes=None):
    """Run this worker's deterministic shard; atomically persist and batch-upload results.

    A successful ``results/<job_id>.json`` skips on resume. ``.err.json`` is diagnostic
    only and is retried on the next invocation. Worker assignment is stable by job hash.
    """
    worker_index, worker_count = map(int, worker)
    if worker_count < 1 or not 0 <= worker_index < worker_count:
        raise ValueError("worker must satisfy 0 <= index < worker_count")
    if flush_every < 1:
        raise ValueError("flush_every must be positive")

    started = time.time()
    jobs = list(jobs)
    todo = []
    skipped = 0
    for job in jobs:
        jid = job_id(job)
        if int(jid, 16) % worker_count != worker_index:
            continue
        if _completed_result_exists(jid):
            skipped += 1
            continue
        todo.append((jid, job))

    print(f"Worker {worker_index}/{worker_count}: {len(todo)} jobs pending; {skipped} already complete")
    pending_uploads = []
    completed = failed = 0

    def flush():
        nonlocal pending_uploads
        if pending_uploads and getattr(store, "REPO", ""):
            store.put_many(pending_uploads, message="Upload SR job results")
        pending_uploads = []

    for jid, job in todo:
        if max_minutes is not None and (time.time() - started) >= float(max_minutes) * 60:
            print("Worker time budget reached; stopping cleanly before next job")
            break

        result_rel = f"results/{jid}.json"
        error_rel = f"results/{jid}.err.json"
        try:
            result = fn(job)
            if not isinstance(result, dict):
                raise TypeError("Job function must return a dictionary")
            result.setdefault("status", "ok")
            store.write_json_atomic(result_rel, {
                "job_id": jid, "job": job, "result": result, "written_at": time.time()
            })
            old_error = store.LOCAL / error_rel
            if old_error.exists():
                old_error.unlink()
            pending_uploads.append(result_rel)
            completed += 1
        except Exception:
            error = {
                "status": "error",
                "traceback": traceback.format_exc()[-12000:],
            }
            store.write_json_atomic(error_rel, {
                "job_id": jid, "job": job, "result": error, "written_at": time.time()
            })
            pending_uploads.append(error_rel)
            failed += 1

        if len(pending_uploads) >= flush_every:
            flush()

    flush()
    summary = {
        "worker": [worker_index, worker_count],
        "planned": len(jobs),
        "skipped_completed": skipped,
        "attempted": completed + failed,
        "completed": completed,
        "failed": failed,
        "elapsed_seconds": round(time.time() - started, 3),
        "remote_upload_configured": bool(getattr(store, "REPO", "")),
    }
    print(summary)
    if not getattr(store, "REPO", ""):
        print("WARNING: results are local only; configure the private Hugging Face store before unattended runs.")
    return summary
