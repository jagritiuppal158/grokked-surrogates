"""Generate SRSD research replicates using the versioned YAML protocol."""
import argparse, hashlib, json
from pathlib import Path
from src.data.srsd_registry import load_registry
from src.data.research_protocol import make_replicate, save_replicate
from src.infra.config import load_cfg


def _verify_selection(selection, expected_hash=None):
    supplied_hash = selection.get("sha256")
    payload = {k: v for k, v in selection.items() if k not in {"sha256", "complete"}}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    actual_hash = hashlib.sha256(canonical.encode()).hexdigest()
    if not selection.get("complete") or supplied_hash != actual_hash:
        raise SystemExit("Equation selection is incomplete or its SHA-256 is invalid; refusing research data generation.")
    if expected_hash and actual_hash != expected_hash:
        raise SystemExit("Equation selection hash does not match the research YAML; refusing generation.")
    return actual_hash


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="research_data", help="Research protocol YAML (default: configs/research_data.yaml)")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--N", type=int, required=True)
    p.add_argument("--noise", type=float, required=True)
    p.add_argument("--rep", type=int, required=True)
    p.add_argument("--out", default="research_data")
    a = p.parse_args()
    cfg = load_cfg(a.config)
    if a.noise not in cfg["noise_levels"]:
        raise SystemExit(f"noise must be one of {cfg['noise_levels']}")
    registry_path = Path(cfg["registry"])
    selection_path = Path(cfg["selection_file"])
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    _verify_selection(selection, cfg.get("selection_sha256"))
    registry = {r["srsd_id"]: r for r in load_registry(registry_path)}
    selected = selection[a.split]
    missing = set(selected) - set(registry)
    if missing:
        raise SystemExit(f"Selected IDs missing from verified registry: {sorted(missing)}")
    for eid in selected:
        spec = registry[eid]
        data = make_replicate(
            spec, a.N, a.noise, a.rep,
            n_mon=int(cfg["monitoring_samples"]),
            n_test=int(cfg["test_samples"]),
            n_ext=int(cfg["extrapolation_samples"]),
            shell=float(cfg["extrapolation_shell_fraction"]),
            max_rejection_fraction=float(cfg["max_invalid_fraction"]),
        )
        prefix = f"{eid}_N{a.N}_noise{a.noise:g}_r{a.rep}"
        paths = save_replicate(data, a.out, prefix)
        print(f"{eid}: {paths[0]} | {paths[1]}")

if __name__ == "__main__":
    main()
