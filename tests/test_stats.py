from src.eval.stats import paired_effect, holm_adjust, decide_effect, power_sim


def test_paired_effect_and_holm_decision():
    a={f'e{i}':[0.8,0.9,0.85] for i in range(8)}
    b={f'e{i}':[0.5,0.6,0.55] for i in range(8)}
    r=paired_effect(a,b,n_boot=500,seed=3)
    assert r['estimate'] > 0.1
    adj=holm_adjust([r['p'],0.5])[0]
    d=decide_effect(r,adj)
    assert d['decision']=='supported'


def test_power_sim_is_reproducible():
    a=power_sim(0.1,n_sim=100,seed=7)
    b=power_sim(0.1,n_sim=100,seed=7)
    assert a==b
    assert 0 <= a['power'] <= 1
