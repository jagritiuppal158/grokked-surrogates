
import json
import hashlib

from src.data.verify_frozen import verify_frozen_benchmark


def create_snapshot(tmp_path):
    dataset = tmp_path / "dataset.npz"
    dataset_manifest = tmp_path / "dataset.json"
    split = tmp_path / "split.npz"
    split_manifest = tmp_path / "split.json"

    for path in (dataset, dataset_manifest, split, split_manifest):
        path.write_bytes(b"test artifact")

    snapshot = {
        "datasets": [
            {
                "dataset_file": str(dataset),
                "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
                "dataset_manifest_sha256": hashlib.sha256(
                    dataset_manifest.read_bytes()
                ).hexdigest(),
                "split_file": str(split),
                "split_sha256": hashlib.sha256(split.read_bytes()).hexdigest(),
                "split_manifest_sha256": hashlib.sha256(
                    split_manifest.read_bytes()
                ).hexdigest(),
            }
        ]
    }

    snapshot_path = tmp_path / "snapshot.json"
    snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")

    return snapshot_path, dataset, dataset_manifest, split, split_manifest


def test_verify_frozen_passes(tmp_path):
    snapshot_path, *_ = create_snapshot(tmp_path)

    report = verify_frozen_benchmark(snapshot_path)

    assert report["passed"] is True
    assert report["passed_checks"] == 4
    assert report["total_checks"] == 4


def test_verify_frozen_detects_modified_file(tmp_path):
    snapshot_path, dataset, *_ = create_snapshot(tmp_path)

    dataset.write_bytes(b"modified")

    report = verify_frozen_benchmark(snapshot_path)

    assert report["passed"] is False
    assert len(report["failed_checks"]) == 1


def test_verify_frozen_detects_missing_file(tmp_path):
    snapshot_path, dataset, *_ = create_snapshot(tmp_path)

    dataset.unlink()

    report = verify_frozen_benchmark(snapshot_path)

    assert report["passed"] is False
    assert len(report["failed_checks"]) == 1
