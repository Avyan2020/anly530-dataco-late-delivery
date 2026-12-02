"""Final-paper experiments: tuned models, calibration, in-window rule tree, cost-based thresholds,
permutation importance. Builds on run_milestone2.py (same data, features and rolling-origin design).

Usage:  python scripts/run_final.py          (expects data/DataCoSupplyChainDataset.csv; about 15 min on 2 cores)
Outputs: results/final_*.csv, results/final_summary.json, results/tree_rules_last_window.txt
"""
import json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.tree import export_text
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import dataco as D

OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)

df = D.load(ROOT / "data" / "DataCoSupplyChainDataset.csv")
quarters = sorted(df["quarter"].unique()); test_quarters = quarters[4:]
GRIDS = {"logreg": [{"C": c} for c in (0.1, 1.0, 10.0)],
         "rf": [{"min_samples_leaf": m} for m in (20, 50, 200)],
         "hgb": [{"learning_rate": lr, "max_leaf_nodes": nl} for lr in (0.05, 0.1) for nl in (15, 31)]}
TREE_DEPTHS = (2, 3, 4, 5, 6)
# feature groups for permutation importance (correlated fields are permuted together)
GROUPS = {"Shipping mode (+ scheduled days)": ["Shipping Mode", "Days for shipment (scheduled)"],
          "Payment type": ["Type"], "Order hour": ["order_hour"],
          "Other order-time parts": ["order_dow", "order_month", "order_dom"],
          "Customer segment": ["Customer Segment"], "Market and region": ["Market", "Order Region"],
          "Country and state": ["Order Country", "Customer State", "Order State", "Latitude", "Longitude"],
          "Product, category, department": ["Product Name", "Category Name", "Department Name"],
          "Price, quantity, discount": ["Product Price", "Order Item Quantity", "Order Item Discount", "Order Item Discount Rate"]}

def perm_importance(model, test, rng, repeats=3):
    base = roc_auc_score(test[D.TARGET], model.predict_proba(test)[:, 1]); res = {}
    for g, cols in GROUPS.items():
        drops = []
        for _ in range(repeats):
            perm = rng.permutation(len(test)); t2 = test.copy()
            for c in cols: t2[c] = test[c].to_numpy()[perm]
            drops.append(base - roc_auc_score(test[D.TARGET], model.predict_proba(t2)[:, 1]))
        res[g] = float(np.mean(drops))
    return res

rng = np.random.default_rng(D.SEED)
preds, tuning, perm_rows, tree_info = [], [], [], []
for q in test_quarters:
    window, test = df[df["quarter"] < q], df[df["quarter"] == q]
    fit, cal = D.split_window(window)
    row = {"order_id": test[D.ORDER_ID].to_numpy(), "quarter": str(q), "y": test[D.TARGET].to_numpy(), "row": test.index.to_numpy()}
    for n in ("majority", "mode_rule", "lookup"): row[n] = D.fit_predict(n, window, test)
    for n in ("logreg", "rf", "hgb"): row[n + "_default"] = D.fit_predict(n, window, test)
    # rule tree: depth chosen on the chronological hold-out inside the window
    best = max(TREE_DEPTHS, key=lambda d_: roc_auc_score(cal[D.TARGET], D.make_tree(d_).fit(fit, fit[D.TARGET]).predict_proba(cal)[:, 1]))
    tree = D.make_tree(best).fit(window, window[D.TARGET]); row["tree"] = tree.predict_proba(test)[:, 1]
    tuning.append({"test_quarter": str(q), "model": "tree", "choice": f"max_depth={best}"})
    if q == test_quarters[-1]:
        names = tree.named_steps["pre"].get_feature_names_out()
        open(OUT / "tree_rules_last_window.txt", "w").write(f"Window: all quarters before {q}; max_depth={best}\n" +
                                                            export_text(tree.named_steps["clf"], feature_names=list(names), decimals=3))
    for n in ("logreg", "rf", "hgb"):
        scores = []
        for pars in GRIDS[n]:
            m = D.make_model(n, **pars).fit(fit, fit[D.TARGET])
            scores.append((roc_auc_score(cal[D.TARGET], m.predict_proba(cal)[:, 1]), pars))
        auc_cal, pars = max(scores, key=lambda s: s[0])
        tuning.append({"test_quarter": str(q), "model": n, "choice": json.dumps(pars), "inner_auc": auc_cal})
        m75 = D.make_model(n, **pars).fit(fit, fit[D.TARGET]); pc = m75.predict_proba(cal)[:, 1]
        p75 = m75.predict_proba(test)[:, 1]
        row[n + "_raw75"] = p75
        row[n + "_platt"] = D.platt_fit(pc, cal[D.TARGET].to_numpy())(p75)
        row[n + "_iso"] = D.isotonic_fit(pc, cal[D.TARGET].to_numpy())(p75)
        mfull = D.make_model(n, **pars).fit(window, window[D.TARGET]); row[n + "_tuned"] = mfull.predict_proba(test)[:, 1]
        if n in ("rf", "hgb"):
            for g, dv in perm_importance(mfull, test, rng).items():
                perm_rows.append({"test_quarter": str(q), "model": n, "group": g, "auc_drop": dv})
    preds.append(pd.DataFrame(row)); log("done", q)
pooled = pd.concat(preds, ignore_index=True)
pooled.to_csv(OUT / "final_rolling_predictions.csv.gz", index=False)
pd.DataFrame(tuning).to_csv(OUT / "final_tuning_choices.csv", index=False)
pd.DataFrame(perm_rows).to_csv(OUT / "final_permutation_importance_by_quarter.csv", index=False)
(pd.DataFrame(perm_rows).groupby(["model", "group"]).auc_drop.agg(mean_drop="mean", min_drop="min", max_drop="max").reset_index()
   .sort_values(["model", "mean_drop"], ascending=[True, False]).to_csv(OUT / "final_permutation_importance.csv", index=False))

MODELS = [c for c in pooled.columns if c not in ("order_id", "quarter", "y", "row")]
y = pooled["y"].to_numpy(); rows = []; perq = []
for m in MODELS:
    mt = D.metrics(y, pooled[m]); qa = [roc_auc_score(g["y"], g[m]) if g[m].nunique() > 1 else 0.5 for _, g in pooled.groupby("quarter")]
    rows.append({"model": m, "pooled_auc": mt["roc_auc"], "pooled_pr_auc": mt["pr_auc"], "brier": mt["brier"], "log_loss": mt["log_loss"],
                 "ece": D.expected_calibration_error(y, pooled[m]), "mean_quarter_auc": np.mean(qa), "sd_quarter_auc": np.std(qa, ddof=1),
                 "min_quarter_auc": np.min(qa), "max_quarter_auc": np.max(qa)})
    for (qq, g) in pooled.groupby("quarter"):
        perq.append({"quarter": qq, "model": m, "auc": roc_auc_score(g["y"], g[m]) if g[m].nunique() > 1 else 0.5})
summ = pd.DataFrame(rows); summ.to_csv(OUT / "final_summary.csv", index=False)
pd.DataFrame(perq).to_csv(OUT / "final_per_quarter_auc.csv", index=False)
log("summary written")

# ---- cost-based threshold analysis (cost of a false alarm = 1, cost of a missed late order = r) ----
def cost(yv, flag, r): return (r * np.sum((yv == 1) & ~flag) + np.sum((yv == 0) & flag)) / len(yv) * 1000
cost_models = ["mode_rule", "lookup", "tree", "logreg_platt", "rf_platt", "rf_iso", "hgb_platt", "hgb_iso", "rf_tuned", "hgb_tuned"]
crows = []
for r in (1, 2, 5, 10):
    t_star = 1 / (1 + r)
    crows.append({"ratio": r, "policy": "flag none", "threshold": np.nan, "cost_per_1000": cost(y, np.zeros(len(y), bool), r)})
    crows.append({"ratio": r, "policy": "flag all", "threshold": np.nan, "cost_per_1000": cost(y, np.ones(len(y), bool), r)})
    for m in cost_models:
        f = pooled[m].to_numpy() >= t_star; crows.append({"ratio": r, "policy": m, "threshold": t_star, "cost_per_1000": cost(y, f, r),
                                                          "flagged_share": f.mean(), "recall": f[y == 1].mean(), "precision": y[f].mean() if f.any() else np.nan})
pd.DataFrame(crows).to_csv(OUT / "final_cost_analysis.csv", index=False)
grid = np.linspace(0.05, 0.95, 91); cc = []
for m in ["mode_rule", "lookup", "tree", "rf_iso", "hgb_iso"]:
    for t in grid: cc.append({"model": m, "threshold": t, "cost_per_1000_r2": cost(y, pooled[m].to_numpy() >= t, 2)})
pd.DataFrame(cc).to_csv(OUT / "final_cost_curve_r2.csv", index=False)

# ---- order-clustered bootstrap: AUC and cost differences ---------------------------------------
log("bootstrap")
oid = pooled["order_id"].to_numpy(); uniq, inv = np.unique(oid, return_inverse=True)
order_rows = [np.flatnonzero(inv == k) for k in range(len(uniq))]
brng = np.random.default_rng(D.SEED); B = 300
cmp_auc = ["mode_rule", "lookup", "tree", "rf_default", "rf_tuned", "hgb_tuned", "logreg_tuned"]
cmp_cost = ["mode_rule", "lookup", "tree", "rf_iso", "hgb_iso", "logreg_platt"]
store = []
for b in range(B):
    idx = np.concatenate([order_rows[k] for k in brng.integers(0, len(uniq), len(uniq))]); yb = y[idx]; rec = {}
    for m in cmp_auc: rec["auc_" + m] = roc_auc_score(yb, pooled[m].to_numpy()[idx])
    for m in cmp_cost: rec["cost2_" + m] = cost(yb, pooled[m].to_numpy()[idx] >= 1 / 3, 2)
    for m in ("rf_tuned", "rf_iso", "rf_platt", "hgb_tuned", "hgb_iso", "hgb_platt", "logreg_tuned", "logreg_platt"):
        rec["brier_" + m] = float(np.mean((pooled[m].to_numpy()[idx] - yb) ** 2))
    store.append(rec)
bs = pd.DataFrame(store); S = summ.set_index("model")
def diff(a, b, kind):
    d = bs[f"{kind}_{a}"] - bs[f"{kind}_{b}"]
    point = {"auc": lambda m: S.loc[m, "pooled_auc"], "brier": lambda m: S.loc[m, "brier"],
             "cost2": lambda m: float(cost(y, pooled[m].to_numpy() >= 1 / 3, 2))}[kind]
    return {"metric": kind, "comparison": f"{a} minus {b}", "diff": point(a) - point(b), "ci_low": d.quantile(.025), "ci_high": d.quantile(.975)}
out = [diff(a, b, "auc") for a, b in [("rf_tuned", "mode_rule"), ("hgb_tuned", "mode_rule"), ("logreg_tuned", "mode_rule"), ("tree", "mode_rule"),
                                       ("tree", "lookup"), ("rf_tuned", "lookup"), ("rf_tuned", "tree"), ("rf_tuned", "rf_default"), ("rf_tuned", "hgb_tuned")]]
out += [diff(a, b, "brier") for a, b in [("rf_iso", "rf_tuned"), ("rf_platt", "rf_tuned"), ("hgb_iso", "hgb_tuned"), ("hgb_platt", "hgb_tuned"), ("logreg_platt", "logreg_tuned")]]
out += [diff(a, b, "cost2") for a, b in [("tree", "mode_rule"), ("lookup", "mode_rule"), ("rf_iso", "mode_rule"), ("hgb_iso", "mode_rule"), ("tree", "rf_iso")]]
pd.DataFrame(out).to_csv(OUT / "final_bootstrap_differences.csv", index=False)

rel = []
for m in ["mode_rule", "lookup", "tree", "rf_tuned", "rf_iso", "hgb_tuned", "hgb_iso", "logreg_tuned", "logreg_platt"]:
    b_ = pd.cut(pooled[m], np.linspace(0, 1, 11), include_lowest=True)
    g = pooled.groupby(b_, observed=True).agg(mean_pred=(m, "mean"), obs_rate=("y", "mean"), n=("y", "size")).reset_index(drop=True)
    g.insert(0, "model", m); rel.append(g)
pd.concat(rel).to_csv(OUT / "final_reliability_bins.csv", index=False)
json.dump({"pooled_test_rows": int(len(pooled)), "pooled_test_orders": int(len(uniq)), "late_rate_test": float(y.mean()),
           "seconds": round(time.time() - t0)}, open(OUT / "final_summary.json", "w"), indent=2)
log("finished")
