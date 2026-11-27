"""Étape 6 — compléments : (a) analyse secondaire 8–15 items (E5), (b) latence sans cache (E6).

Usage : python -I analyze_final.py <dossier_low8> <dossier_latence> <dossier_sortie>
Mêmes outils statistiques que analyze.py (protocole v4, section 8).
"""
import sys, os, glob
import numpy as np
import pandas as pd

LOW8, LAT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
B, SEED = 10_000, 42
MODELS = ["0.5B", "1.5B", "3B"]
KS = [1, 2, 4, 8]


def ci(x):
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


def perm_p(d, rng):
    obs = abs(d.mean())
    signs = rng.choice(np.array([-1.0, 1.0]), size=(B, len(d)))
    return (np.sum(np.abs((signs * d).mean(1)) >= obs - 1e-12) + 1) / (B + 1)


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj


# ------------------------------------------------------------ (a) 8–15 items, LaMP-2
rows, rows_k = [], []
conds = ["k0"] + [f"bm25_k{k}" for k in KS]
n = None
for model in MODELS:
    S, V, T, users = {}, {}, {}, None
    for c in conds:
        d = pd.read_csv(f"{LOW8}/results/LaMP_2__{model}__{c}.csv").sort_values("user_id")
        u = d.user_id.astype(str).to_numpy()
        users = u if users is None else users
        assert (u == users).all()
        S[c], V[c], T[c] = d.score.to_numpy(float), d.valid.to_numpy(), d.n_input_tokens.mean()
    n = len(users)
    idx = np.random.default_rng(SEED).integers(0, n, size=(B, n))
    rng = np.random.default_rng(SEED + 7 + MODELS.index(model))
    boot = {c: S[c][idx].mean(1) for c in conds}
    comps = conds[1:]
    p = [perm_p(S[c] - S["k0"], rng) for c in comps]
    pa = dict(zip(comps, holm(p)))
    for c in conds:
        lo, hi = ci(boot[c])
        r = dict(model=model, condition=c, n=n, acc=S[c].mean(), acc_lo=lo, acc_hi=hi,
                 invalid=1 - V[c].mean(), tokens=T[c])
        if c != "k0":
            dlo, dhi = ci(boot[c] - boot["k0"])
            r.update(delta=(S[c] - S["k0"]).mean(), d_lo=dlo, d_hi=dhi, p_holm=pa[c],
                     harm=np.mean(S[c] < S["k0"]))
        rows.append(r)
    dvec = [(S[c] - S["k0"]).mean() for c in comps]
    sig = any(pa[c] < 0.05 and dvec[i] > 0 for i, c in enumerate(comps))
    m = max(dvec)
    ks = 0 if (not sig or m <= 0) else next(k for k, dd in zip(KS, dvec) if dd >= 0.9 * m)
    db = np.stack([boot[c] - boot["k0"] for c in comps], 1)
    mx = db.max(1); first = (db >= 0.9 * mx[:, None]).argmax(1)
    kb = np.where(mx <= 0, 0, np.array(KS)[first])
    rows_k.append(dict(model=model, kstar=ks, kstar_lo=np.percentile(kb, 2.5), kstar_hi=np.percentile(kb, 97.5),
                       kbest=KS[int(np.argmax(dvec))], delta_best=m))
pd.DataFrame(rows).to_csv(f"{OUT}/low8_conditions.csv", index=False)
pd.DataFrame(rows_k).to_csv(f"{OUT}/low8_kstar.csv", index=False)

# ------------------------------------------------------------ (b) latence sans cache
lat = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(f"{LAT}/latency_nocache/*.csv")))
rows_l = []
for (task, model, cond), g in lat.groupby(["task", "model", "condition"]):
    x = g.latency_s.to_numpy()
    bi = np.random.default_rng(SEED).integers(0, len(x), size=(B, len(x)))
    med_b = np.median(x[bi], 1)
    rows_l.append(dict(task=task, model=model, condition=cond, n=len(x), median_s=np.median(x),
                       lo=ci(med_b)[0], hi=ci(med_b)[1], mean_s=x.mean(),
                       in_tok=g.n_input_tokens.mean(), out_tok=g.n_output_tokens.mean()))
L = pd.DataFrame(rows_l)
L.to_csv(f"{OUT}/latency_nocache.csv", index=False)

# régression latence ~ a + b·tokens_entrée + c·tokens_sortie (par tâche × modèle, prédictions seulement)
rows_fit = []
pred = lat[lat.condition != "summary_build"]
for (task, model), g in pred.groupby(["task", "model"]):
    X = np.c_[np.ones(len(g)), g.n_input_tokens / 1000, g.n_output_tokens]
    coef, *_ = np.linalg.lstsq(X, g.latency_s.to_numpy(), rcond=None)
    yhat = X @ coef
    r2 = 1 - np.sum((g.latency_s - yhat) ** 2) / np.sum((g.latency_s - g.latency_s.mean()) ** 2)
    rho = pd.Series(g.n_input_tokens.to_numpy()).corr(pd.Series(g.latency_s.to_numpy()), method="spearman")
    rows_fit.append(dict(task=task, model=model, intercept_s=coef[0], s_per_1k_in=coef[1],
                         s_per_out_tok=coef[2], r2=r2, spearman_in=rho))
pd.DataFrame(rows_fit).to_csv(f"{OUT}/latency_fit.csv", index=False)

# n* en temps : construction du résumé / (latence RAG k_best − latence sum)   (k_best : tableau B)
KBEST = {("LaMP_2", m): "bm25_k16" for m in MODELS}
KBEST.update({("LaMP_3", "0.5B"): "bm25_k8", ("LaMP_3", "1.5B"): "bm25_k16", ("LaMP_3", "3B"): "bm25_k8",
              ("LaMP_5", "0.5B"): "bm25_k2", ("LaMP_5", "1.5B"): "bm25_k8", ("LaMP_5", "3B"): "bm25_k4"})
rows_n = []
for (task, model), kb in KBEST.items():
    med = L[(L.task == task) & (L.model == model)].set_index("condition").median_s
    saving = med[kb] - med["sum"]
    rows_n.append(dict(task=task, model=model, kbest=kb, lat_k0=med["k0"], lat_kbest=med[kb],
                       lat_k16=med["bm25_k16"], lat_sum=med["sum"], lat_build=med["summary_build"],
                       nstar_time=med["summary_build"] / saving if saving > 0 else np.inf))
pd.DataFrame(rows_n).to_csv(f"{OUT}/nstar_time.csv", index=False)
print("ok", n)
