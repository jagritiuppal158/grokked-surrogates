
"""Create a frozen benchmark snapshot from generated datasets."""

import hashlib
import json
from pathlib import Path

from src.data.config import load_data_config
from src.data.audit import audit_configured_datasets


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze_benchmark(config_path="configs/data.yaml", output_path="data/benchmark_frozen.json"):
    audit = audit_configured_datasets(config_path)

    if not audit["passed"]:
        raise RuntimeError("Cannot freeze benchmark: audit failed.")

    config = load_data_config(config_path)
    dataset_config = config["dataset"]
    split_config = config.get("splitting", {})

    records = []

    for equation_id in config["equations"]:
        for seed in dataset_config["seeds"]:
            dataset_path = Path(dataset_config["output_dir"]) / f"{equation_id}_seed{seed}.npz"
            dataset_manifest_path = dataset_path.with_suffix(".json")

            split_dir = Path(split_config.get("output_dir", "data/splits"))
            split_path = split_dir / f"{equation_id}_seed{seed}_splits.npz"
            split_manifest_path = split_path.with_suffix(".json")

            with dataset_manifest_path.open("r", encoding="utf-8") as file:
                dataset_manifest = json.load(file)

            with split_manifest_path.open("r", encoding="utf-8") as file:
                split_manifest = json.load(file)

            records.append(
                {
                    "equation_id": equation_id,
                    "seed": seed,
                    "dataset_file": dataset_path.as_posix(),
                    "dataset_sha256": sha256_file(dataset_path),
                    "dataset_manifest_sha256": sha256_file(dataset_manifest_path),
                    "split_file": split_path.as_posix(),
                    "split_sha256": sha256_file(split_path),
                    "split_manifest_sha256": sha256_file(split_manifest_path),
                    "expression": dataset_manifest["expression"],
                    "split_sizes": split_manifest["split_sizes"],
                    "split_ratios": split_manifest["ratios"],
                }
            )

    snapshot = {
        "benchmark_status": "frozen",
        "dataset_samples": dataset_config["default_samples"],
        "equations": config["equations"],
        "seeds": dataset_config["seeds"],
        "split_ratios": split_config.get("ratios", [0.70, 0.15, 0.15]),
        "datasets": records,
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(snapshot, file, indent=4)

    print(f"Benchmark frozen: {len(records)} dataset artifacts recorded.")
    print(f"Snapshot saved to: {output_path}")

    return snapshot


if __name__ == "__main__":
    freeze_benchmark()
