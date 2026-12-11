import numpy as np
from src.data.srsd_registry import load_registry
from src.train.lu_curve import lu_curve, u_minimum
from src.train.train_job import train_job

SPEC = {r["srsd_id"]: r for r in load_registry("prereg/srsd_equations_verified.json")}["FeynmanICh18Eq16"]


def test_scale_one_reproduces_training_curve(tmp_path):
    r = train_job(SPEC, 32, 0.0, [0, 1], [1.0, 3.0], 3e-3, 1e-3, "tanh", 16, 2, steps=100, n_eval=10, n_snaps=4,
                  n_mon=300, device="cpu", root=tmp_path)
    c = lu_curve(SPEC, r["job_dir"], 100, scales=[0.5, 1.0, 2.0], n_mon=300)
    np.testing.assert_allclose(c["train"][1], r["curves"]["train"][-1], rtol=1e-4, atol=1e-8)
    np.testing.assert_allclose(c["mon"][1], r["curves"]["mon"][-1], rtol=1e-4, atol=1e-8)
    assert c["norm"][2][0] > c["norm"][1][0] > c["norm"][0][0]
    s, n, v = u_minimum(c, 0); assert s in (0.5, 1.0, 2.0) and v > 0
