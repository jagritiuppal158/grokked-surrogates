"""Stable, label-derived random seeds shared across the pipeline."""
import hashlib


def seed_from(*parts) -> int:
    payload = "|".join(map(str, parts)).encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:8], 16)
