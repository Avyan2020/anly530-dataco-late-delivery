"""Build final-paper figures from results/final_*.csv (run after scripts/run_final.py)."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; R, F = ROOT / "results", ROOT / "figures"; F.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8984", "axes.labelcolor": "#2b2b2a", "xtick.color": "#52514e", "ytick.color": "#52514e"})
COL = {"mode_rule": "#52514e", "lookup": "#6250d6", "tree": "#6250d6", "logreg": "#2a78d6", "hgb": "#eb6834", "rf": "#1baf7a"}

# Figure 4: reliability before and after calibration
rel = pd.read_csv(R / "final_reliability_bins.csv")
fig, axs = plt.subplots(1, 3, figsize=(9.2, 3.5), sharey=True)
for ax, (title, raw, cal, c) in zip(axs, [("Random forest", "rf_tuned", "rf_iso", COL["rf"]), ("Gradient boosting", "hgb_tuned", "hgb_iso", COL["hgb"]),
                                           ("Logistic regression", "logreg_tuned", "logreg_platt", COL["logreg"])]):
    ax.plot([0, 1], [0, 1], color="#bdbcb6", lw=1.2, ls=":")
    d = rel[rel.model == raw]; ax.plot(d.mean_pred, d.obs_rate, color=c, marker="o", ms=4, lw=1.6, ls="--", label="Uncalibrated")
    d = rel[rel.model == cal]; ax.plot(d.mean_pred, d.obs_rate, color=c, marker="s", ms=4, lw=2, label="Calibrated")
    ax.set_title(title, fontsize=10); ax.set_xlabel("Mean predicted probability"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(color="#e6e5e0", lw=.8); ax.legend(frameon=False, fontsize=8, loc="upper left")
axs[0].set_ylabel("Observed late rate"); fig.tight_layout(); fig.savefig(F / "fig4_calibration.png", dpi=200); plt.close(fig)

# Figure 5: expected cost against flagging threshold (cost ratio 2)
cc = pd.read_csv(R / "final_cost_curve_r2.csv"); ca = pd.read_csv(R / "final_cost_analysis.csv")
fig, ax = plt.subplots(figsize=(7.2, 3.8))
LAB = {"mode_rule": "Mode rule", "lookup": "Hand-chosen lookup", "tree": "Rule tree (learned in window)", "rf_iso": "Random forest + isotonic", "hgb_iso": "Gradient boosting + isotonic"}
CL = {"mode_rule": COL["mode_rule"], "lookup": COL["lookup"], "tree": "#2a78d6", "rf_iso": COL["rf"], "hgb_iso": COL["hgb"]}
for m in LAB:
    d = cc[cc.model == m]; ax.plot(d.threshold, d.cost_per_1000_r2, color=CL[m], lw=2, ls="--" if m == "lookup" else "-", label=LAB[m])
for pol, ls_ in [("flag none", "#8a8984"), ("flag all", "#bdbcb6")]:
    v = ca[(ca.ratio == 2) & (ca.policy == pol)].cost_per_1000.iloc[0]; ax.axhline(v, color=ls_, lw=1.2, ls=":"); ax.text(0.953, v + 6, pol, ha="right", fontsize=8, color="#52514e")
ax.axvline(1 / 3, color="#2b2b2a", lw=.8, ls="-."); ax.text(1 / 3 + .01, 640, "t* = 1/3 (cost ratio 2)", fontsize=8)
ax.set_xlabel("Flagging threshold on predicted probability"); ax.set_ylabel("Expected cost per 1,000 order lines")
ax.grid(axis="y", color="#e6e5e0", lw=.8); ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.22))
fig.tight_layout(); fig.savefig(F / "fig5_cost_curve.png", dpi=200); plt.close(fig)

# Figure 6: permutation importance (held-out quarters)
pi = pd.read_csv(R / "final_permutation_importance.csv")
mdl = "rf" if "rf" in pi.model.unique() else pi.model.iloc[0]
fig, ax = plt.subplots(figsize=(7.2, 3.8)); w = 0.38
order = pi[pi.model == "rf"].sort_values("mean_drop").group.tolist()
for j, m in enumerate(["rf", "hgb"]):
    d = pi[pi.model == m].set_index("group").loc[order]
    ax.barh(np.arange(len(order)) + (j - .5) * w, d.mean_drop, w - .03, color=COL[m], label={"rf": "Random forest", "hgb": "Gradient boosting"}[m])
ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=8); ax.set_xlabel("Mean drop in ROC-AUC when the feature group is permuted")
ax.grid(axis="x", color="#e6e5e0", lw=.8); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(F / "fig6_permutation_importance.png", dpi=200); plt.close(fig)
print("final figures written")

# Figure 1 of the manuscript: rolling-origin ROC-AUC by test quarter (tuned models, rule tree, baselines)
pq = pd.read_csv(R / "final_per_quarter_auc.csv")
fig, ax = plt.subplots(figsize=(7.2, 3.8))
spec = [("mode_rule", "Shipping-mode rule", "#52514e", "s", "--"), ("lookup", "Hand-chosen lookup", "#6250d6", "D", "--"),
        ("tree", "Rule tree (learned in window)", "#2a78d6", "o", "-"), ("rf_tuned", "Random forest (tuned)", "#1baf7a", "v", "-"),
        ("hgb_tuned", "Gradient boosting (tuned)", "#eb6834", "^", "-"), ("logreg_tuned", "Logistic regression (tuned)", "#a3a29c", "x", "-")]
for m, lab, c, mk, ls_ in spec:
    d = pq[pq.model == m]; ax.plot(d.quarter, d.auc, color=c, marker=mk, ms=5, lw=2, ls=ls_, label=lab)
ax.set_ylabel("ROC-AUC on the next quarter"); ax.set_xlabel("Test quarter (trained on all earlier quarters)")
ax.set_ylim(0.70, 0.84); ax.grid(axis="y", color="#e6e5e0", lw=.8); ax.tick_params(axis="x", rotation=30)
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left"); fig.tight_layout(); fig.savefig(F / "fig7_rolling_final.png", dpi=200); plt.close(fig)
print("rolling figure written")
