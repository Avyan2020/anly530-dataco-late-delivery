"""Build report figures from results/*.csv (run after scripts/run_milestone2.py)."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; R, F = ROOT / "results", ROOT / "figures"; F.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8984", "axes.labelcolor": "#2b2b2a", "xtick.color": "#52514e", "ytick.color": "#52514e"})
COL = {"mode_rule": "#52514e", "lookup": "#6250d6", "logreg": "#2a78d6", "hgb": "#eb6834", "rf": "#1baf7a"}
LAB = {"mode_rule": "Mode rule", "lookup": "Mode × hour × type lookup", "logreg": "Logistic regression", "hgb": "Gradient boosting", "rf": "Random forest"}
MK = {"mode_rule": "s", "lookup": "D", "logreg": "o", "hgb": "^", "rf": "v"}

# Figure 1: ROC-AUC by rolling-origin test quarter
po = pd.read_csv(R / "rolling_origin_per_quarter.csv")
fig, ax = plt.subplots(figsize=(7.2, 3.8))
for m in ["mode_rule", "lookup", "logreg", "hgb", "rf"]:
    d = po[po.model == m]
    ax.plot(d.test_quarter, d.roc_auc, color=COL[m], marker=MK[m], ms=5, lw=2, ls="--" if m in ("mode_rule", "lookup") else "-", label=LAB[m])
ax.set_ylabel("ROC-AUC on next quarter"); ax.set_xlabel("Test quarter (training = all earlier quarters)")
ax.set_ylim(0.70, 0.84); ax.grid(axis="y", color="#e6e5e0", lw=.8); ax.tick_params(axis="x", rotation=30)
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
fig.tight_layout(); fig.savefig(F / "fig1_rolling_auc.png", dpi=200); plt.close(fig)

# Figure 2: validation design comparison
cv = pd.read_csv(R / "validation_design_comparison.csv")
designs = [("random_ungrouped_lines", "Random split,\nlines not grouped"), ("random_grouped_by_order", "Random split,\ngrouped by order"), ("rolling_origin", "Rolling origin\n(by quarter)")]
models = ["logreg", "hgb", "rf"]
fig, ax = plt.subplots(figsize=(7.2, 3.8)); w = 0.25
for j, m in enumerate(models):
    vals = [cv[(cv.design == d) & (cv.model == m)]["pooled_auc_2016Q1_on"].iloc[0] for d, _ in designs]
    bars = ax.bar(np.arange(3) + (j - 1) * w, vals, w - 0.03, color=COL[m], label=LAB[m])
    for x, v in zip(np.arange(3) + (j - 1) * w, vals):
        ax.text(x, v + 0.004, f"{v:.3f}", ha="center", fontsize=8, color="#2b2b2a")
ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in designs]); ax.set_ylim(0.70, 0.88)
ax.set_ylabel("Pooled ROC-AUC (2016Q1 onward)"); ax.grid(axis="y", color="#e6e5e0", lw=.8); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8, loc="upper right"); fig.tight_layout(); fig.savefig(F / "fig2_validation_designs.png", dpi=200); plt.close(fig)

# Figure 3: reliability curves (pooled rolling predictions)
rel = pd.read_csv(R / "reliability_bins.csv")
fig, ax = plt.subplots(figsize=(4.8, 4.2)); ax.plot([0, 1], [0, 1], color="#bdbcb6", lw=1.2, ls=":")
for m in ["lookup", "logreg", "hgb", "rf"]:
    d = rel[rel.model == m]; ax.plot(d.mean_pred, d.obs_rate, color=COL[m], marker=MK[m], ms=5, lw=1.8, ls="--" if m == "lookup" else "-", label=LAB[m])
ax.set_xlabel("Mean predicted probability (bin)"); ax.set_ylabel("Observed late rate"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.grid(color="#e6e5e0", lw=.8); ax.legend(frameon=False, fontsize=8, loc="upper left"); fig.tight_layout(); fig.savefig(F / "fig3_reliability.png", dpi=200); plt.close(fig)
print("figures written")
