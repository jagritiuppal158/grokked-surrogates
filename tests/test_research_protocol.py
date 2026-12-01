import os
import numpy as np
import pytest
from src.data.research_protocol import make_replicate, visible, final_eval_data, data_hash, save_replicate, LOCKED

SPEC={"srsd_id":"test_eq","fn":lambda X:X[:,0]*X[:,1],"variables":["x","y"],"lo":[1.,1.],"hi":[2.,2.],"valid_lo":[0.1,0.1],"valid_hi":[3.,3.],"dist":["uniform","log"]}


def test_research_protocol_shapes_noise_and_locked(monkeypatch):
    monkeypatch.setenv("ANALYSIS_FREEZE","1")
    d=make_replicate(SPEC,64,0.01,0,n_mon=100,n_test=120,n_ext=80,include_locked=True)
    assert d["X_train"].shape==(64,2)
    assert d["X_sel"].shape==(16,2)
    assert d["X_mon"].shape==(100,2)
    assert d["X_test"].shape==(120,2)
    assert d["X_ext"].shape==(80,2)
    assert not set(visible(d)).intersection(LOCKED)
    assert np.all(np.isfinite(d["yc_mon"]))
    assert np.all(np.any((d["X_ext"]<1.)|(d["X_ext"]>2.), axis=1))


def test_reproducibility_and_distinct_replicates():
    a=make_replicate(SPEC,64,0.0,0,n_mon=50)
    b=make_replicate(SPEC,64,0.0,0,n_mon=50)
    c=make_replicate(SPEC,64,0.0,1,n_mon=50)
    assert data_hash(a)==data_hash(b)
    assert data_hash(a)!=data_hash(c)


def test_final_data_requires_freeze(monkeypatch):
    monkeypatch.delenv("ANALYSIS_FREEZE",raising=False)
    with pytest.raises(RuntimeError): make_replicate(SPEC,32,0.0,0,n_mon=20,include_locked=True)
    d=make_replicate(SPEC,32,0.0,0,n_mon=20)
    assert not set(d).intersection(LOCKED)
    monkeypatch.setenv("ANALYSIS_FREEZE","1")
    locked=make_replicate(SPEC,32,0.0,0,n_mon=20,n_test=20,n_ext=20,include_locked=True)
    assert set(final_eval_data(locked))==set(LOCKED)


def test_saved_replicate_never_persists_locked_arrays(tmp_path, monkeypatch):
    monkeypatch.setenv("ANALYSIS_FREEZE","1")
    d=make_replicate(SPEC,32,0.0,0,n_mon=20,n_test=20,n_ext=20,include_locked=True)
    npz,sidecar=save_replicate(d,tmp_path,"privacy")
    with np.load(npz,allow_pickle=False) as saved:
        assert not set(saved.files).intersection(LOCKED)
    import json
    meta=json.loads(sidecar.read_text())
    assert meta["locked_test_and_extrapolation_persisted"] is False


def test_signed_distribution_shell_is_outside_absolute_training_box():
    signed = {"srsd_id":"signed_eq", "fn":lambda X:X[:,0]+X[:,1],
              "variables":["x","y"], "lo":[1.,1.], "hi":[2.,2.],
              "valid_lo":[-4.,-4.], "valid_hi":[4.,4.],
              "dist":["uniform_signed","uniform_signed"]}
    from src.data.research_protocol import _shell
    X, _, _ = _shell(signed, np.random.default_rng(4), 500, shell=0.5)
    outside = np.any((np.abs(X) < 1.) | (np.abs(X) > 2.), axis=1)
    assert outside.all()
