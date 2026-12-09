import json
import numpy as np
import torch
from src.data.srsd_registry import load_registry
from src.train.train_job import train_job, job_id

REG = {r["srsd_id"]: r for r in load_registry("prereg/srsd_equations_verified.json")}
SPEC = REG["FeynmanICh18Eq16"]
KW = dict(N=32, noise=0.0, reps=[0, 1], alpha=1.0, lr=3e-3, wd=1e-3, act="tanh", width=16, depth=2,
          steps=200, n_eval=20, n_snaps=5, n_mon=300, device="cpu")


def test_resume_equals_uninterrupted(tmp_path):
    full = train_job(SPEC, root=tmp_path / "A", **KW)
    part = train_job(SPEC, root=tmp_path / "B", ckpt_every=50, stop_at=100, **KW)
    assert part["status"] == "interrupted"
    res = train_job(SPEC, root=tmp_path / "B", ckpt_every=50, **KW)
    assert res["status"] == "done" and res["resumed_from"] == 100
    assert res["curves"]["step"] == full["curves"]["step"]          # no duplicated eval rows
    np.testing.assert_allclose(res["curves"]["train"], full["curves"]["train"], rtol=1e-5, atol=1e-8)
    a = torch.load(tmp_path / "A" / "jobs" / job_id("FeynmanICh18Eq16", 32, 0.0, 1.0, 3e-3, 1e-3, "tanh") / "snaps" / "step_200.pt")
    b = torch.load(tmp_path / "B" / "jobs" / job_id("FeynmanICh18Eq16", 32, 0.0, 1.0, 3e-3, 1e-3, "tanh") / "snaps" / "step_200.pt")
    for k in a:
        torch.testing.assert_close(a[k], b[k])


def test_leftover_tmp_file_is_ignored(tmp_path):
    jd = tmp_path / "jobs" / job_id("FeynmanICh18Eq16", 32, 0.0, 1.0, 3e-3, 1e-3, "tanh")
    jd.mkdir(parents=True); (jd / "ckpt.pt.tmp").write_bytes(b"half-written garbage")
    assert train_job(SPEC, root=tmp_path, **KW)["status"] == "done"


def test_loss_goes_down_and_signals_finite(tmp_path):
    kw = dict(KW, steps=1500, n_eval=15)
    c = train_job(SPEC, root=tmp_path, **kw)["curves"]
    assert c["train"][-1][0] < 0.1 * c["train"][0][0]
    for k in ("wnorm", "erank", "mon"):
        assert np.isfinite(np.array(c[k])).all()
    assert (tmp_path / "jobs").exists() and json.loads(next((tmp_path / "jobs").glob("*/meta.json")).read_text())["reps"] == [0, 1]


def test_batched_adamw_matches_torch_adamw():
    from src.train.train_job import BatchedAdamW
    torch.manual_seed(0)
    w0 = torch.randn(2, 5, 3)
    a = torch.nn.Parameter(w0.clone()); b = torch.nn.Parameter(w0[0].clone())
    ours = BatchedAdamW([a], lr=[3e-3, 3e-3], wd=[0.1, 0.1]); ref = torch.optim.AdamW([b], lr=3e-3, weight_decay=0.1)
    for _ in range(20):
        g = torch.randn(5, 3)
        a.grad = torch.stack([g, g]); b.grad = g.clone()
        ours.step(); ref.step()
    torch.testing.assert_close(a.detach()[0], b.detach(), rtol=1e-5, atol=1e-6)


def test_per_replicate_wd_equals_separate_runs(tmp_path):
    kw = dict(KW, reps=[0, 0], wd=[1e-3, 3e-1], steps=150)
    both = train_job(SPEC, root=tmp_path / "both", **{k: v for k, v in kw.items() if k != "wd"}, wd=kw["wd"])["curves"]
    for j, w in enumerate(kw["wd"]):
        solo = train_job(SPEC, root=tmp_path / f"solo{j}", **dict(kw, reps=[0], wd=w))["curves"]
        np.testing.assert_allclose([row[j] for row in both["train"]], [row[0] for row in solo["train"]], rtol=1e-4, atol=1e-7)
    assert both["train"][-1][0] != both["train"][-1][1]       # the two wd values really behave differently
