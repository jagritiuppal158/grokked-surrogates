from src.infra.seeds import seed_from
from src.infra.manifest import job_id, reconcile


def test_seed_is_stable_and_label_sensitive():
    assert seed_from("eq", 10, 0.01, 2, "train") == seed_from("eq", 10, 0.01, 2, "train")
    assert seed_from("eq", 10, 0.01, 2, "train") != seed_from("eq", 10, 0.01, 2, "test")


def test_job_id_stable():
    assert job_id({"b": 2, "a": 1}) == job_id({"a": 1, "b": 2})


def test_manifest_reconcile_pending(tmp_path):
    rows = reconcile([{"eq": "x", "rep": 0}], tmp_path)
    assert rows[0]["status"] == "pending"
