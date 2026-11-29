
"""
Configured dataset generation runner.

Loads dataset-generation settings from YAML and generates datasets
for every configured equation and seed.
"""

from src.data.config import load_data_config
from src.data.make_data import generate_and_save_dataset


def run_generation(config_path="configs/data.yaml"):
    config = load_data_config(config_path)

    dataset_config = config["dataset"]
    equations = config["equations"]
    n_samples = dataset_config["default_samples"]
    seeds = dataset_config["seeds"]
    output_dir = dataset_config["output_dir"]

    results = []

    for equation_id in equations:
        for seed in seeds:
            result = generate_and_save_dataset(
                equation_id=equation_id,
                n_samples=n_samples,
                seed=seed,
                output_dir=output_dir,
            )

            results.append(result)

            print(
                f"Generated {equation_id} | seed={seed} | "
                f"dataset={result['dataset_path']}"
            )

    print(f"\nGeneration complete: {len(results)} datasets generated.")

    return results


if __name__ == "__main__":
    run_generation()
