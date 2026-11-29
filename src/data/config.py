
"""
Configuration loader for the dataset generation pipeline.

Reads dataset-generation settings from YAML files and validates
the configuration before datasets are generated.
"""

from pathlib import Path
import yaml


def load_data_config(config_path="configs/data.yaml"):

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping.")

    dataset = config.get("dataset")
    equations = config.get("equations")

    if not isinstance(dataset, dict):
        raise ValueError("Missing or invalid dataset configuration.")

    if not isinstance(equations, list) or not equations:
        raise ValueError("Equations must be a non-empty list.")

    output_dir = dataset.get("output_dir")
    n_samples = dataset.get("default_samples")
    seeds = dataset.get("seeds")

    if not isinstance(output_dir, str) or not output_dir.strip():
        raise ValueError("output_dir must be a non-empty string.")

    if not isinstance(n_samples, int) or isinstance(n_samples, bool) or n_samples <= 0:
        raise ValueError("default_samples must be a positive integer.")

    if not isinstance(seeds, list) or not seeds:
        raise ValueError("seeds must be a non-empty list.")

    for seed in seeds:
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("Every seed must be an integer.")

    for equation_id in equations:
        if not isinstance(equation_id, str):
            raise ValueError("Every equation ID must be a string.")

    return config
