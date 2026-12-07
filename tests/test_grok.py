import numpy as np
from src.infra.config import load_cfg
from src.train.grok_detect import classify, classify_cfg, sensitivity

S = np.unique(np.round(np.logspace(0, 5, 200)))


def curve(fit_at, gen_at):
    tr = np.where(S >= fit_at, 1e-6, 0.5) if fit_at else np.full_like(S, 0.5)
    mo = np.where(S >= gen_at, 1e-5, 0.5) if gen_at else np.full_like(S, 0.5)
    return tr, mo


def test_grok():
    tr, mo = curve(1e3, 5e4)
    r = classify(S, tr, mo)
    assert r["label"] == "grok" and r["t_gen"] / r["t_fit"] >= 10


def test_direct_generalise():
    tr, mo = curve(2e3, 2.2e3)
    assert classify(S, tr, mo)["label"] == "direct_generalise"


def test_memorise_only():
    tr, mo = curve(1e3, None)
    assert classify(S, tr, mo)["label"] == "memorise_only"


def test_never_fit():
    tr, mo = curve(None, None)
    assert classify(S, tr, mo)["label"] == "never_fit"


def test_single_dip_does_not_count():
    tr, mo = curve(1e3, None)
    mo = mo.copy(); mo[100] = 1e-6          # one lucky eval
    assert classify(S, tr, mo)["label"] == "memorise_only"


def test_config_thresholds_and_sensitivity():
    tr, mo = curve(1e3, 5e4)
    assert classify_cfg(S, tr, mo, load_cfg("train"))["label"] == "grok"
    labels = set(sensitivity(S, tr, mo).values())
    assert "grok" in labels
