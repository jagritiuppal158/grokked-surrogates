
"""
Automated tests for the dataset configuration loader.

Tests configuration loading, valid settings, malformed configurations,
invalid parameter values, and missing configuration files.
"""

import pytest

from src.data.config import load_data_config
from src.data.make_data import generate_from_config


def write_config(tmp_path, content):
    config_path = tmp_path / "data.yaml"
    config_path.write_text(content, encoding="utf-8")
    return config_path


def test_load_valid_config(tmp_path):

    config_path = write_config(
        tmp_path,
        """
dataset:
  output_dir: data/generated
  default_samples: 1000
  seeds:
    - 42
    - 123
    - 456

equations:
  - poly_001
  - poly_002
  - trig_001
""",
    )

    config = load_data_config(config_path)

    assert config["dataset"]["default_samples"] == 1000
    assert config["dataset"]["seeds"] == [42, 123, 456]
    assert config["equations"] == ["poly_001", "poly_002", "trig_001"]


def test_missing_config_file(tmp_path):

    missing_path = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError):
        load_data_config(missing_path)


def test_rejects_empty_config(tmp_path):

    config_path = write_config(tmp_path, "")

    with pytest.raises(ValueError):
        load_data_config(config_path)


def test_rejects_missing_dataset_section(tmp_path):

    config_path = write_config(
        tmp_path,
        """
equations:
  - poly_001
""",
    )

    with pytest.raises(ValueError):
        load_data_config(config_path)


def test_rejects_empty_equations(tmp_path):

    config_path = write_config(
        tmp_path,
        """
dataset:
  output_dir: data/generated
  default_samples: 1000
  seeds:
    - 42

equations: []
""",
    )

    with pytest.raises(ValueError):
        load_data_config(config_path)


def test_rejects_invalid_sample_count(tmp_path):

    config_path = write_config(
        tmp_path,
        """
dataset:
  output_dir: data/generated
  default_samples: -10
  seeds:
    - 42

equations:
  - poly_001
""",
    )

    with pytest.raises(ValueError):
        load_data_config(config_path)


def test_rejects_invalid_seeds(tmp_path):

    config_path = write_config(
        tmp_path,
        """
dataset:
  output_dir: data/generated
  default_samples: 1000
  seeds:
    - invalid

equations:
  - poly_001
""",
    )

    with pytest.raises(ValueError):
        load_data_config(config_path)


def test_rejects_invalid_output_dir(tmp_path):

    config_path = write_config(
        tmp_path,
        """
dataset:
  output_dir: ""
  default_samples: 1000
  seeds:
    - 42

equations:
  - poly_001
""",
    )

    with pytest.raises(ValueError):
        load_data_config(config_path)


def test_rejects_non_string_equation_id(tmp_path):

    config_path = write_config(
        tmp_path,
        """
dataset:
  output_dir: data/generated
  default_samples: 1000
  seeds:
    - 42

equations:
  - 123
""",
    )

    with pytest.raises(ValueError):
        load_data_config(config_path)

def test_generate_from_config(tmp_path):

    config_path = write_config(
        tmp_path,
        f"""
dataset:
  output_dir: {tmp_path.as_posix()}/generated
  default_samples: 100
  seeds:
    - 42
    - 123

equations:
  - poly_001
  - trig_001
""",
    )

    results = generate_from_config(config_path)

    assert len(results) == 4

    for result in results:
        assert result["dataset_path"].exists()
        assert result["manifest_path"].exists()


def test_generate_from_config_correct_count(tmp_path):

    config_path = write_config(
        tmp_path,
        f"""
dataset:
  output_dir: {tmp_path.as_posix()}/generated
  default_samples: 50
  seeds:
    - 42

equations:
  - poly_001
  - poly_002
  - trig_001
""",
    )

    results = generate_from_config(config_path)

    assert len(results) == 3


def test_generate_from_config_correct_shapes(tmp_path):

    config_path = write_config(
        tmp_path,
        f"""
dataset:
  output_dir: {tmp_path.as_posix()}/generated
  default_samples: 200
  seeds:
    - 42

equations:
  - multi_001
""",
    )

    results = generate_from_config(config_path)

    assert results[0]["X"].shape == (200, 2)
    assert results[0]["y"].shape == (200,)