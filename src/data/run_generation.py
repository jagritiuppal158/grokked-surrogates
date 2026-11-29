
"""
Configured dataset generation and splitting runner.

Loads dataset-generation settings from YAML, generates datasets
for every configured equation and seed, and optionally creates
train/validation/test splits.
"""

from src.data.config import load_data_config
from src.data.make_data import generate_and_save_dataset
from src.data.split import split_and_save_dataset


def run_generation(config_path="configs/data.yaml"):
    config = load_data_config(config_path)

    dataset_config = config["dataset"]
    splitting_config = config.get("splitting", {})

    equations = config["equations"]
    n_samples = dataset_config["default_samples"]
    seeds = dataset_config["seeds"]
    dataset_dir = dataset_config["output_dir"]

    split_enabled = splitting_config.get("enabled", False)
    split_output_dir = splitting_config.get("output_dir", "data/splits")
    ratios = tuple(splitting_config.get("ratios", (0.70, 0.15, 0.15)))

    results = []

    for equation_id in equations:
        for seed in seeds:
            generated = generate_and_save_dataset(
                equation_id=equation_id,
                n_samples=n_samples,
                seed=seed,
                output_dir=dataset_dir,
            )

            result = dict(generated)

            if split_enabled:
                split_result = split_and_save_dataset(
                    equation_id=equation_id,
                    seed=seed,
                    dataset_dir=dataset_dir,
                    output_dir=split_output_dir,
                    ratios=ratios,
                )

                result["split_path"] = split_result["split_path"]
                result["split_manifest_path"] = split_result["manifest_path"]

            results.append(result)

            message = (
                f"Generated {equation_id} | seed={seed} | "
                f"dataset={generated['dataset_path']}"
            )

            if split_enabled:
                message += f" | splits={result['split_path']}"

            print(message)

    print(f"\nPipeline complete: {len(results)} datasets processed.")

    return results


if __name__ == "__main__":
    run_generation()
