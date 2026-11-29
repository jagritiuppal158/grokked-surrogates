
"""Verify generated benchmark artifacts against the frozen snapshot."""

import hashlib
import json
from pathlib import Path


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_frozen_benchmark(snapshot_path="data/benchmark_frozen.json"):
    snapshot_path = Path(snapshot_path)

    with snapshot_path.open("r", encoding="utf-8") as file:
        snapshot = json.load(file)

    checks = []

    for record in snapshot["datasets"]:
        files = [
            (record["dataset_file"], record["dataset_sha256"]),
            (
                record["dataset_file"].replace(".npz", ".json"),
                record["dataset_manifest_sha256"],
            ),
            (record["split_file"], record["split_sha256"]),
            (
                record["split_file"].replace(".npz", ".json"),
                record["split_manifest_sha256"],
            ),
        ]

        for file_path, expected_hash in files:
            path = Path(file_path)

            if not path.exists():
                checks.append(
                    {
                        "file": file_path,
                        "passed": False,
                        "reason": "missing",
                    }
                )
                continue

            actual_hash = sha256_file(path)
            checks.append(
                {
                    "file": file_path,
                    "passed": actual_hash == expected_hash,
                    "reason": (
                        "match"
                        if actual_hash == expected_hash
                        else "hash mismatch"
                    ),
                }
            )

    failed = [check for check in checks if not check["passed"]]

    return {
        "passed": len(failed) == 0,
        "total_checks": len(checks),
        "passed_checks": len(checks) - len(failed),
        "failed_checks": failed,
        "checks": checks,
    }


if __name__ == "__main__":
    report = verify_frozen_benchmark()

    print(f"Checks: {report['total_checks']}")
    print(f"Passed: {report['passed_checks']}")
    print(f"Failed: {len(report['failed_checks'])}")

    if report["passed"]:
        print("Frozen benchmark integrity verified.")
    else:
        for failure in report["failed_checks"]:
            print(f"FAIL: {failure['file']} | {failure['reason']}")

        raise SystemExit("Frozen benchmark integrity verification failed.")
