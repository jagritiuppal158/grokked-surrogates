"""Strict YAML configuration loading."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_cfg(name: str, config_dir: str | Path | None = None):
    path = Path(config_dir) / name if config_dir else ROOT / "configs" / (name if name.endswith(".yaml") else f"{name}.yaml")
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as f:
        value = yaml.safe_load(f)
    if not isinstance(value, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {path}")
    return value
