"""Figures 3 (qualité × latence), A1 (latence × tokens) et A2 (analyse 8–15 items) — sortie d'analyze_final.py.
Usage : python -I figures_final.py <out> <figures> <dossier_grille_complete>
Qualité de la figure 3 et référence ≥ 16 items de la figure A2 : lues dans <dossier_grille_complete>/results
(mêmes 500 utilisateurs que analyze.py ; IC bootstrap sur les utilisateurs, 10 000 rééchantillonnages).
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

OUT, FIG, GRIDDIR = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(FIG, exist_ok=True)
MODELS = ["0.5B", "1.5B", "3B"]
COL = {"0.5B": "#257de0", "1.5B": "#f47230", "3B": "#00b894"}
MK = {"0.5B": "o", "1.5B": "s", "3B": "^"}
TNAME = {"LaMP_2": "LaMP-2 (movie tags)", "LaMP_3": "LaMP-3 (product ratings)", "LaMP_5": "LaMP-5 (paper titles)"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def grid_quality(task, model, cond, B=10_000, seed=42):
    """Moyenne et IC 95 % (bootstrap utilisateurs) de la métrique principale dans la grille complète."""
    x = pd.read_csv(f"{GRIDDIR}/results/{task}__{model}__{cond}.csv").sort_values("user_id").score.to_numpy(float)
    idx = np.random.default_rng(seed).integers(0, len(x), size=(B, len(x)))
    b = x[idx].mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)


# ---------------- Figure A1 : latence médiane (batch 1, sans cache) × tokens d'entrée
L = pd.read_csv(f"{OUT}/latency_nocache.csv")
fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.2))
for ax, t in zip(axes, ["LaMP_2", "LaMP_3", "LaMP_5"]):
    style(ax)
    for m in MODELS:
        g = L[(L.task == t) & (L.model == m)].set_index("condition")
        cs = ["k0"] + [f"bm25_k{k}" for k in [1, 2, 4, 8, 16]]
        x, y = g.loc[cs, "in_tok"], g.loc[cs, "median_s"]
        ax.fill_between(x, g.loc[cs, "lo"], g.loc[cs, "hi"], color=COL[m], alpha=0.12, lw=0)
        ax.plot(x, y, "-", color=COL[m], lw=1.6)
        ax.plot(x, y, MK[m], ms=4, color=COL[m], mec="white", mew=0.6)
        ax.plot(g.loc["sum", "in_tok"], g.loc["sum", "median_s"], "D", ms=5, mfc="white", mec=INK, mew=0.9)
        ax.annotate(m, (x.iloc[-1], y.iloc[-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7)
    ax.set_title(TNAME[t], fontsize=8, color=INK)
    ax.set_xlabel("mean input tokens", fontsize=7)
    ax.set_ylim(bottom=0)
axes[0].set_ylabel("median latency, batch 1 (s)", fontsize=7)
h = [plt.Line2D([], [], color=COL[m], marker=MK[m], lw=1.6, label=m) for m in MODELS]
h += [plt.Line2D([], [], color=INK, marker="D", mfc="white", lw=0, label="summary (inference only)")]
fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.06))
fig.tight_layout(rect=(0, 0, 1, 0.93))
for ext in ["pdf", "png"]:
    fig.savefig(f"{FIG}/figA1_latency_tokens.{ext}", dpi=200, bbox_inches="tight")

# ---------------- Figure A2 : LaMP-2, Δ(k) chez les utilisateurs à 8–15 items vs ≥ 16 items
D = pd.read_csv(f"{OUT}/low8_conditions.csv").dropna(subset=["delta"])
# Δ(k) = Acc(k) − Acc(0), BM25, échantillon principal (≥ 16 items, N = 500), lu dans la grille
MAIN = {m: [grid_quality("LaMP_2", m, f"bm25_k{k}", B=1)[0] for k in [1, 2, 4, 8]] for m in MODELS}
K0 = {m: grid_quality("LaMP_2", m, "k0", B=1)[0] for m in MODELS}
KS = [1, 2, 4, 8]; x = np.log2(KS)
fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.1), sharey=True)
for ax, m in zip(axes, MODELS):
    style(ax); ax.axhline(0, color=INK2, lw=0.8)
    g = D[D.model == m].set_index("condition").loc[[f"bm25_k{k}" for k in KS]]
    ax.fill_between(x, g.d_lo, g.d_hi, color=COL[m], alpha=0.12, lw=0)
    ax.plot(x, g.delta, "-", color=COL[m], lw=1.6)
    for xi, (_, r) in zip(x, g.iterrows()):
        s = r.p_holm < 0.05
        ax.plot(xi, r.delta, MK[m], ms=5, mfc=COL[m] if s else "white", mec="white" if s else COL[m], mew=0.9)
    ax.plot(x, np.array(MAIN[m]) - K0[m], "--", color=INK2, lw=1.0)
    ax.set_xticks(x); ax.set_xticklabels(KS); ax.set_xlabel("$k$ (BM25 items)", fontsize=7)
    ax.set_title(f"Qwen2.5-{m}", fontsize=8, color=INK)
axes[0].set_ylabel("Δ accuracy vs $k$=0", fontsize=7)
h = [plt.Line2D([], [], color=INK2, lw=1.6, marker="o", label="users with 8–15 items (N = 334), 95% CI"),
     plt.Line2D([], [], color=INK2, lw=1.0, ls="--", label="users with ≥ 16 items (N = 500), main sample"),
     plt.Line2D([], [], color=INK2, marker="o", mfc=INK2, lw=0, label="sig. (Holm)"),
     plt.Line2D([], [], color=INK2, marker="o", mfc="white", lw=0, label="n.s.")]
fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.12))
fig.tight_layout(rect=(0, 0, 1, 0.88))
for ext in ["pdf", "png"]:
    fig.savefig(f"{FIG}/figA2_low8.{ext}", dpi=200, bbox_inches="tight")
print("ok")

# ---------------- Figure 3 (exploratoire) : qualité × latence, les 3 tailles sur le même axe
# Qualité : grille complète (N = 500, IC bootstrap) ; latence : médiane batch 1 sans cache (50 premiers utilisateurs).
MET = {"LaMP_2": "Accuracy", "LaMP_3": "MAE (↓)", "LaMP_5": "ROUGE-L"}
fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.3))
for ax, t in zip(axes, ["LaMP_2", "LaMP_3", "LaMP_5"]):
    style(ax)
    for m in MODELS:
        g = L[(L.task == t) & (L.model == m)].set_index("condition")
        cs = ["k0"] + [f"bm25_k{k}" for k in [1, 2, 4, 8, 16]]
        q = pd.DataFrame({c: grid_quality(t, m, c) for c in cs + ["sum"]}, index=["y", "lo", "hi"]).T
        a = q.y
        ax.vlines(g.loc[cs + ["sum"], "median_s"], q.loc[cs + ["sum"], "lo"], q.loc[cs + ["sum"], "hi"],
                  color=COL[m], lw=0.7, alpha=0.5)
        ax.plot(g.loc[cs, "median_s"], a.loc[cs], "-", color=COL[m], lw=1.4)
        ax.plot(g.loc[cs, "median_s"], a.loc[cs], MK[m], ms=4, color=COL[m], mec="white", mew=0.6)
        ax.plot(g.loc["sum", "median_s"], a.loc["sum"], "D", ms=5, mfc="white", mec=COL[m], mew=1.0)
        ax.plot(g.loc["k0", "median_s"], a.loc["k0"], MK[m], ms=6.5, color=COL[m], mec=INK, mew=0.9)
    ax.set_xscale("log")
    tk = [0.03, 0.1, 0.3, 1, 3]
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(tk))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([str(v) for v in tk]))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("median latency, batch 1 (s, log)", fontsize=7)
    ax.set_title(TNAME[t], fontsize=8, color=INK)
    ax.set_ylabel(MET[t], fontsize=7)
    if t == "LaMP_3":
        ax.invert_yaxis()
h = [plt.Line2D([], [], color=COL[m], marker=MK[m], lw=1.4, label=f"{m}, BM25 $k$=0…16") for m in MODELS]
h += [plt.Line2D([], [], color=INK2, marker="o", ms=6.5, mec=INK, lw=0, label="$k$=0"),
      plt.Line2D([], [], color=INK2, marker="D", mfc="white", lw=0, label="summary")]
fig.legend(handles=h, loc="upper center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.06))
fig.tight_layout(rect=(0, 0, 1, 0.93))
for ext in ["pdf", "png"]:
    fig.savefig(f"{FIG}/fig3_quality_latency.{ext}", dpi=200, bbox_inches="tight")
print("ok fig3")
