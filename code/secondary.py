"""Métriques secondaires (protocole v4, section 7) pour les 117 runs de la grille complète.
Usage : python -I secondary.py <dossier_grille_complete> <dossier_sortie>
LaMP-2 : F1 macro sur les 15 tags (même appel que analyze.py) ; LaMP-3 : RMSE ;
LaMP-5 : ROUGE-1 (titre nettoyé), ROUGE-1 et ROUGE-L bruts (sortie brute, espaces retirés).
IC 95 % bootstrap sur les utilisateurs : 10 000 rééchantillonnages (1 000 pour le F1, plus lent).
"""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

G, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
MODELS = ["0.5B", "1.5B", "3B"]
KS = [1, 2, 4, 8, 16]
CONDS = ["k0"] + [f"bm25_k{k}" for k in KS] + [f"ctr_k{k}" for k in KS] + ["sum", "sum_bm25_k1"]
tags = json.load(open(f"{G}/data_format.json"))["LaMP_2"]["tags_from_input"]


def boot_mean(x, B=10_000, seed=42):
    idx = np.random.default_rng(seed).integers(0, len(x), size=(B, len(x)))
    b = x[idx].mean(1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


rows = []
for task in ["LaMP_2", "LaMP_3", "LaMP_5"]:
    for m in MODELS:
        for c in CONDS:
            d = pd.read_csv(f"{G}/results/{task}__{m}__{c}.csv").sort_values("user_id")
            if task == "LaMP_2":
                g, p = d.gold.astype(str).to_numpy(), d.prediction.astype(str).to_numpy()
                v = f1_score(g, p, labels=tags, average="macro", zero_division=0)
                idx = np.random.default_rng(42).integers(0, len(d), size=(1000, len(d)))
                b = [f1_score(g[i], p[i], labels=tags, average="macro", zero_division=0) for i in idx]
                rows.append(dict(task=task, model=m, condition=c, metric="macro_F1", value=v,
                                 lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
            elif task == "LaMP_3":
                e2 = d.score.to_numpy(float) ** 2          # score = erreur absolue
                idx = np.random.default_rng(42).integers(0, len(d), size=(10_000, len(d)))
                b = np.sqrt(e2[idx].mean(1))
                rows.append(dict(task=task, model=m, condition=c, metric="RMSE", value=np.sqrt(e2.mean()),
                                 lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
            else:
                for col, name in [("rouge1", "ROUGE-1"), ("rouge1_raw", "ROUGE-1_raw"), ("rougeL_raw", "ROUGE-L_raw"),
                                  ("score", "ROUGE-L")]:
                    x = d[col].to_numpy(float)
                    lo, hi = boot_mean(x)
                    rows.append(dict(task=task, model=m, condition=c, metric=name, value=x.mean(), lo=lo, hi=hi))
S = pd.DataFrame(rows)
S.to_csv(f"{OUT}/secondary_metrics.csv", index=False)

# Tableau LaTeX (annexe D) : valeurs ponctuelles, 3 décimales
LAB = {"k0": "$k=0$", "sum": "\\cond{sum}", "sum_bm25_k1": "\\cond{sum+k1}"}
LAB.update({f"bm25_k{k}": f"BM25 $k={k}$" for k in KS}); LAB.update({f"ctr_k{k}": f"Contr.\\ $k={k}$" for k in KS})
def val(t, met, m, c):
    r = S[(S.task == t) & (S.metric == met) & (S.model == m) & (S.condition == c)]
    return f"{r.value.iloc[0]:.3f}".replace("0.", ".", 1)
lines = ["\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
         "\\begin{tabular}{@{}l rrr rrr rrr rrr@{}}", "\\toprule",
         " & \\multicolumn{3}{c}{LaMP-2 macro-F1 $\\uparrow$} & \\multicolumn{3}{c}{LaMP-3 RMSE $\\downarrow$}"
         " & \\multicolumn{3}{c}{LaMP-5 ROUGE-1 $\\uparrow$} & \\multicolumn{3}{c}{LaMP-5 raw ROUGE-L $\\uparrow$} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(l){11-13}",
         "Condition" + " & 0.5B & 1.5B & 3B" * 4 + " \\\\", "\\midrule"]
for c in CONDS:
    cells = [val("LaMP_2", "macro_F1", m, c) for m in MODELS] + [val("LaMP_3", "RMSE", m, c) for m in MODELS] \
          + [val("LaMP_5", "ROUGE-1", m, c) for m in MODELS] + [val("LaMP_5", "ROUGE-L_raw", m, c) for m in MODELS]
    lines.append(LAB[c] + " & " + " & ".join(cells) + " \\\\")
    if c in ("k0", "bm25_k16", "ctr_k16"):
        lines.append("\\midrule")
lines += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Secondary metrics (mean over 500 users): macro-F1 over the 15 LaMP-2 tags, RMSE on LaMP-3, "
          "ROUGE-1 on cleaned LaMP-5 titles, and ROUGE-L on raw LaMP-5 outputs (whitespace stripped only), "
          "comparable to the official LaMP script. 95\\% bootstrap CIs are in the released \\texttt{secondary\\_metrics.csv}.}",
          "\\label{tab:secondary}", "\\end{table*}"]
open(f"{OUT}/secondary_table.tex", "w").write("\n".join(lines) + "\n")
print("ok", len(S))
