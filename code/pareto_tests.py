"""Tests exploratoires des comparaisons entre tailles citées pour la figure 3 (mêmes 500 utilisateurs).
Usage : python -I pareto_tests.py <dossier_grille_complete>
Score orienté (plus grand = mieux) ; test de permutation apparié (inversion de signe, 10 000) ; IC bootstrap.
Holm sur l'ensemble des comparaisons listées.
"""
import sys
import numpy as np, pandas as pd
G = sys.argv[1]; B = 10_000
SIGN = {"LaMP_2": 1, "LaMP_3": -1, "LaMP_5": 1}
PAIRS = [  # (tâche, config A, config B) : A = plus grand modèle avec peu d'items, B = meilleur 0,5B
    ("LaMP_2", ("1.5B", "bm25_k2"), ("0.5B", "bm25_k16")),
    ("LaMP_2", ("3B", "bm25_k2"), ("0.5B", "bm25_k16")),
    ("LaMP_3", ("1.5B", "k0"), ("0.5B", "bm25_k8")),
    ("LaMP_3", ("3B", "k0"), ("0.5B", "bm25_k8")),
]
def load(t, m, c):
    d = pd.read_csv(f"{G}/results/{t}__{m}__{c}.csv").sort_values("user_id")
    return d.user_id.astype(str).to_numpy(), SIGN[t] * d.score.to_numpy(float)
rows, ps = [], []
for t, a, b in PAIRS:
    ua, xa = load(t, *a); ub, xb = load(t, *b); assert (ua == ub).all()
    d = xa - xb
    rng = np.random.default_rng(42)
    bt = d[rng.integers(0, len(d), size=(B, len(d)))].mean(1)
    null = np.abs((rng.choice([-1.0, 1.0], size=(B, len(d))) * d).mean(1))
    p = (np.sum(null >= abs(d.mean()) - 1e-12) + 1) / (B + 1)
    ps.append(p)
    rows.append(dict(task=t, A=" ".join(a), B=" ".join(b), diff=d.mean(),
                     lo=np.percentile(bt, 2.5), hi=np.percentile(bt, 97.5), p=p))
o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
for r, i in enumerate(o):
    run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1, run)
out = pd.DataFrame(rows); out["p_holm"] = adj
print(out.round(4).to_string())
