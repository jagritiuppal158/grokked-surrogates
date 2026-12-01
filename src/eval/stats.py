"""Equation-level paired inference; replicate pairing is collapsed within equation."""
from __future__ import annotations
import numpy as np


def paired_effect(values_a, values_b, n_boot=10000, seed=0, sesoi=0.10):
    """Inputs: mapping equation -> replicate sequence for each condition.
    Returns mean equation-level paired difference (A-B), bootstrap CI and Wilcoxon p.
    """
    from scipy.stats import wilcoxon
    common=sorted(set(values_a)&set(values_b)); per_eq=[]
    for eq in common:
        a=np.asarray(values_a[eq],float); b=np.asarray(values_b[eq],float)
        n=min(len(a),len(b)); d=(a[:n]-b[:n]); d=d[np.isfinite(d)]
        if len(d): per_eq.append(float(d.mean()))
    if not per_eq: raise ValueError("No paired equation-level observations")
    arr=np.asarray(per_eq); rng=np.random.default_rng(seed); boots=np.empty(n_boot)
    # Two-level bootstrap: resample equations, then replicate observations within each sampled equation.
    groups={eq: (np.asarray(values_a[eq],float)[:min(len(values_a[eq]),len(values_b[eq]))] - np.asarray(values_b[eq],float)[:min(len(values_a[eq]),len(values_b[eq]))]) for eq in common}
    groups={eq:g[np.isfinite(g)] for eq,g in groups.items() if np.isfinite(g).any()}
    eqs=list(groups)
    for i in range(n_boot):
        sampled=rng.choice(eqs,size=len(eqs),replace=True)
        eq_means=[]
        for eq in sampled:
            g=groups[eq]
            eq_means.append(float(rng.choice(g,size=len(g),replace=True).mean()))
        boots[i]=float(np.mean(eq_means))
    try: p=float(wilcoxon(arr,zero_method="zsplit").pvalue)
    except ValueError: p=float("nan")
    lo95,hi95=np.percentile(boots,[2.5,97.5]); lo90,hi90=np.percentile(boots,[5,95])
    return {"estimate":float(arr.mean()),"ci95":[float(lo95),float(hi95)],"ci90":[float(lo90),float(hi90)],"p":p,"n_equations":len(arr),"fraction_improved":float((arr>0).mean()),"fraction_unchanged":float((arr==0).mean()),"fraction_worsened":float((arr<0).mean()),"n_zero_equations":int((arr==0).sum()),"sesoi":sesoi,"decision":"pending_holm_adjustment"}


def holm_adjust(p_values):
    p=np.asarray(p_values,float); n=len(p); order=np.argsort(p); out=np.empty(n); running=0.0
    for rank,idx in enumerate(order):
        running=max(running,(n-rank)*p[idx]); out[idx]=min(1.0,running)
    return out.tolist()


def decide_effect(result, adjusted_p, sesoi=0.10, alpha=0.05):
    """Apply the pre-registered decision rule using the Holm-adjusted p-value."""
    lo95, hi95 = result["ci95"]
    lo90, hi90 = result["ci90"]
    estimate = float(result["estimate"])
    if lo95 > 0 and estimate >= sesoi and adjusted_p < alpha:
        label = "supported"
    elif hi95 < 0:
        label = "negative"
    elif lo90 >= -sesoi and hi90 <= sesoi:
        label = "equivalent"
    else:
        label = "inconclusive"
    return {**result, "holm_adjusted_p": float(adjusted_p), "sesoi": float(sesoi), "decision": label}


def power_sim(spread_sd, sesoi=0.10, n_eq=24, reps=10, n_sim=2000, alpha=0.025, seed=0):
    """Guide-aligned rough power simulation for the equation-level Wilcoxon test."""
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(seed)
    noise_sd = np.sqrt(0.5 / reps)
    hits = 0
    for _ in range(n_sim):
        obs = np.clip(rng.normal(sesoi, spread_sd, n_eq), -1, 1) + rng.normal(0, noise_sd, n_eq)
        try:
            p = float(wilcoxon(obs, zero_method="zsplit").pvalue)
        except ValueError:
            p = 1.0
        hits += p < alpha
    return {"power": hits / n_sim, "simulations": n_sim, "n_equations": n_eq,
            "replicates": reps, "sesoi": sesoi, "alpha": alpha, "spread_sd": spread_sd, "seed": seed}
