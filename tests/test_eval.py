import numpy as np
from src.eval.metrics import nmse, structural_recovery
from src.eval.stats import paired_effect, holm_adjust
from src.eval.failure_accounting import write_failure_ledger


def test_metrics():
    assert nmse([1,2,3],[1,2,3])==0
    assert structural_recovery("x**2+2*x+1","(x+1)**2",["x"])


def test_paired_stats_and_holm():
    a={"e1":[1,1,1],"e2":[1,0,1],"e3":[1,1,1]}
    b={"e1":[0,0,0],"e2":[0,0,0],"e3":[0,0,0]}
    r=paired_effect(a,b,n_boot=200,seed=2)
    assert r["n_equations"]==3 and r["estimate"]>0
    assert holm_adjust([0.01,0.04])==[0.02,0.04]


def test_sr_failures_count_as_not_recovered(tmp_path):
    p=write_failure_ledger([{"job_id":"j1","status":"sr_timeout","recovered":1}],tmp_path/"fail.csv")
    assert "sr_timeout" in p.read_text() and ",0," in p.read_text()


def test_exact_recovery_is_stricter_than_structural():
    from src.eval.metrics import exact_recovery
    assert structural_recovery("x**2 + 2.01*x + 1", "x**2 + 2*x + 1", ["x"]) is False
    assert exact_recovery("x**2 + 2.01*x + 1", "x**2 + 2*x + 1", ["x"], rtol=0.01)
    assert not exact_recovery("x**2 + 2.1*x + 1", "x**2 + 2*x + 1", ["x"], rtol=0.01)
    assert not exact_recovery("x**2 + 2*x", "x**2 + 2*x + 1", ["x"])
