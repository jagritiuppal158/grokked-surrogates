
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
