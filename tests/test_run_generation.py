
"""
Tests for the configured dataset-generation runner.
"""

from src.data.run_generation import run_generation


def test_run_generation(tmp_path):
    config_path = tmp_path / "data.yaml"
    output_dir = tmp_path / "generated"

    config_path.write_text(
        f"""
dataset:
  output_dir: {output_dir.as_posix()}
  default_samples: 100
  seeds:
    - 42
    - 123

equations:
  - poly_001
  - trig_001
""",
        encoding="utf-8",
    )

    results = run_generation(config_path)

    assert len(results) == 4
    assert all(result["dataset_path"].exists() for result in results)
    assert all(result["manifest_path"].exists() for result in results)


def test_run_generation_creates_correct_files(tmp_path):
    config_path = tmp_path / "data.yaml"
    output_dir = tmp_path / "generated"

    config_path.write_text(
        f"""
dataset:
  output_dir: {output_dir.as_posix()}
  default_samples: 50
  seeds:
    - 42

equations:
  - poly_001
""",
        encoding="utf-8",
    )

    results = run_generation(config_path)

    assert len(results) == 1
    assert results[0]["dataset_path"].name == "poly_001_seed42.npz"
    assert results[0]["manifest_path"].name == "poly_001_seed42.json"


def test_run_generation_with_splitting_enabled(tmp_path):
    config_path = tmp_path / "data.yaml"
    output_dir = tmp_path / "generated"
    split_dir = tmp_path / "splits"

    config_path.write_text(
        f"""
dataset:
  output_dir: {output_dir.as_posix()}
  default_samples: 100
  seeds:
    - 42

equations:
  - poly_001

splitting:
  enabled: true
  output_dir: {split_dir.as_posix()}
  ratios:
    - 0.70
    - 0.15
    - 0.15
""",
        encoding="utf-8",
    )

    results = run_generation(config_path)

    assert len(results) == 1
    assert results[0]["dataset_path"].exists()
    assert results[0]["manifest_path"].exists()
    assert results[0]["split_path"].exists()
    assert results[0]["split_manifest_path"].exists()


def test_run_generation_split_sizes(tmp_path):
    config_path = tmp_path / "data.yaml"
    output_dir = tmp_path / "generated"
    split_dir = tmp_path / "splits"

    config_path.write_text(
        f"""
dataset:
  output_dir: {output_dir.as_posix()}
  default_samples: 100
  seeds:
    - 42

equations:
  - poly_001

splitting:
  enabled: true
  output_dir: {split_dir.as_posix()}
  ratios:
    - 0.70
    - 0.15
    - 0.15
""",
        encoding="utf-8",
    )

    run_generation(config_path)

    import numpy as np

    split_path = split_dir / "poly_001_seed42_splits.npz"

    with np.load(split_path) as data:
        assert data["X_train"].shape[0] == 70
        assert data["X_validation"].shape[0] == 15
        assert data["X_test"].shape[0] == 15


def test_run_generation_without_splitting(tmp_path):
    config_path = tmp_path / "data.yaml"
    output_dir = tmp_path / "generated"

    config_path.write_text(
        f"""
dataset:
  output_dir: {output_dir.as_posix()}
  default_samples: 100
  seeds:
    - 42

equations:
  - poly_001
""",
        encoding="utf-8",
    )

    results = run_generation(config_path)

    assert len(results) == 1
    assert results[0]["dataset_path"].exists()
    assert results[0]["manifest_path"].exists()
    assert "split_path" not in results[0]
    assert "split_manifest_path" not in results[0]
