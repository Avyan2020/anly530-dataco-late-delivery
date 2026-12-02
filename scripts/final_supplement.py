"""Supplementary final-paper tables from saved predictions: calibration contrasts (clustered bootstrap),
within-segment AUC, and the learned rule-tree leaves for the last training window.
Run after scripts/run_final.py."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import dataco as D
R = ROOT / "results"
P = pd.read_csv(R / "final_rolling_predictions.csv.gz"); y = P["y"].to_numpy()
df = D.load(ROOT / "data" / "DataCoSupplyChainDataset.csv")

# 1. calibration contrasts against the same base model (fit on the first 75% of each window)
uniq, inv = np.unique(P["order_id"].to_numpy(), return_inverse=True); rows_by = [np.flatnonzero(inv == k) for k in range(len(uniq))]
rng = np.random.default_rng(D.SEED); pairs = [("logreg", "platt"), ("logreg", "iso"), ("rf", "platt"), ("rf", "iso"), ("hgb", "platt"), ("hgb", "iso")]
store = []
for b in range(300):
    idx = np.concatenate([rows_by[k] for k in rng.integers(0, len(uniq), len(uniq))]); yb = y[idx]; rec = {}
    for m, v in pairs:
        a, c = P[f"{m}_{v}"].to_numpy()[idx], P[f"{m}_raw75"].to_numpy()[idx]
        rec[f"brier_{m}_{v}"] = np.mean((a - yb) ** 2) - np.mean((c - yb) ** 2)
        rec[f"ece_{m}_{v}"] = D.expected_calibration_error(yb, a) - D.expected_calibration_error(yb, c)
        rec[f"auc_{m}_{v}"] = roc_auc_score(yb, a) - roc_auc_score(yb, c)
    store.append(rec)
bs = pd.DataFrame(store); out = []
for m, v in pairs:
    for k in ("brier", "ece", "auc"):
        a, c = P[f"{m}_{v}"].to_numpy(), P[f"{m}_raw75"].to_numpy()
        pt = {"brier": lambda q: np.mean((q - y) ** 2), "ece": lambda q: D.expected_calibration_error(y, q), "auc": lambda q: roc_auc_score(y, q)}[k]
        out.append({"model": m, "method": v, "metric": k, "before": pt(c), "after": pt(a), "diff": pt(a) - pt(c),
                    "ci_low": bs[f"{k}_{m}_{v}"].quantile(.025), "ci_high": bs[f"{k}_{m}_{v}"].quantile(.975)})
pd.DataFrame(out).to_csv(R / "final_calibration_contrasts.csv", index=False)

# 2. within-segment AUC
meta = df.loc[P["row"], ["Shipping Mode", "Market", "Customer Segment", "Type"]].reset_index(drop=True); sub = []
for col in meta.columns:
    for lvl, idx in meta.groupby(col).groups.items():
        idx = np.asarray(list(idx)); yy = P.loc[idx, "y"]
        if yy.nunique() < 2: continue
        rec = {"group": col, "level": lvl, "n": len(idx), "late_rate": yy.mean()}
        for m in ("lookup", "tree", "rf_tuned", "hgb_tuned"):
            rec["auc_" + m] = roc_auc_score(yy, P.loc[idx, m]) if P.loc[idx, m].nunique() > 1 else np.nan
        sub.append(rec)
pd.DataFrame(sub).to_csv(R / "final_subgroup_auc.csv", index=False)

# 3. leaves of the tree learned on the last window (all quarters before 2018Q1)
qs = sorted(df["quarter"].unique()); window = df[df["quarter"] < qs[-1]]
depth = int(pd.read_csv(R / "final_tuning_choices.csv").query("model == 'tree'").iloc[-1].choice.split("=")[1])
tree = D.make_tree(depth).fit(window, window[D.TARGET]); t = tree.named_steps["clf"].tree_
names = list(tree.named_steps["pre"].get_feature_names_out()); leaf_id = tree.named_steps["clf"].apply(tree.named_steps["pre"].transform(window))
def path(node, cur=0, conds=()):
    if t.children_left[cur] == -1: return conds if cur == node else None
    for child, sign in ((t.children_left[cur], "<="), (t.children_right[cur], ">")):
        r = path(node, child, conds + (f"{names[t.feature[cur]]} {sign} {t.threshold[cur]:.1f}",))
        if r is not None: return r
leaves = []
for node in np.flatnonzero(t.children_left == -1):
    m = leaf_id == node; leaves.append({"leaf": int(node), "n_lines": int(m.sum()), "late_rate": float(window[D.TARGET].to_numpy()[m].mean()),
                                         "rule": " AND ".join(path(node)).replace("cat__", "").replace("num__", "")})
pd.DataFrame(leaves).sort_values("late_rate").to_csv(R / "final_tree_leaves_last_window.csv", index=False)
print("supplement written")
