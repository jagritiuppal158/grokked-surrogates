"""Single local/Hugging Face store interface. Network dependencies are lazy."""
from __future__ import annotations
import json, os
from pathlib import Path

LOCAL = Path(os.environ.get("GROK_LOCAL", Path.home() / "grok_local")).expanduser()
LOCAL.mkdir(parents=True, exist_ok=True)
REPO = os.environ.get("GROK_HF_REPO", "")


def _token():
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is required for Hugging Face operations; set it as an environment secret.")
    return token


def write_json_atomic(rel, obj):
    p = LOCAL / rel; p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(p)
    return p


def put_many(rels, message="update"):
    if not REPO:
        raise RuntimeError("Set GROK_HF_REPO=owner/repo before uploading.")
    from huggingface_hub import HfApi, CommitOperationAdd
    files = [r for r in rels if (LOCAL / r).is_file()]
    if not files: return None
    api = HfApi(token=_token())
    api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
    ops = [CommitOperationAdd(path_in_repo=r, path_or_fileobj=str(LOCAL / r)) for r in files]
    return api.create_commit(repo_id=REPO, repo_type="dataset", operations=ops, commit_message=message)


def get(rel):
    if not REPO: raise RuntimeError("Set GROK_HF_REPO=owner/repo before downloading.")
    from huggingface_hub import hf_hub_download
    try:
        hf_hub_download(REPO, rel, repo_type="dataset", token=_token(), local_dir=str(LOCAL))
        return True
    except Exception as exc:
        # Do not silently convert authentication/network failures into missing files.
        from huggingface_hub.errors import EntryNotFoundError
        if isinstance(exc, EntryNotFoundError): return False
        raise
