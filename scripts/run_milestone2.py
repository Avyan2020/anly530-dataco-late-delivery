"""Milestone 2 experiments: baselines + candidate models under rolling-origin and random validation.

Usage:  python scripts/run_milestone2.py            (expects data/DataCoSupplyChainDataset.csv)
Outputs: results/*.csv, results/summary.json
"""
import json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import dataco as D

OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)

df = D.load(ROOT / "data" / "DataCoSupplyChainDataset.csv")
y = df[D.TARGET].to_numpy()
quarters = sorted(df["quarter"].unique())
test_quarters = quarters[4:]                      # first test quarter 2016Q1 (4 training quarters minimum)
MODELS = ["majority", "mode_rule", "lookup", "logreg", "rf", "hgb"]
summary = {"rows": len(df), "orders": int(df[D.ORDER_ID].nunique()), "late_rate": float(y.mean()),
           "test_quarters": [str(q) for q in test_quarters]}

# ---- 1. Leakage probes: one-feature models, train <= 2016Q4, test 2017Q1-2018Q1 --------------
log("leakage probes")
tr = df[df["quarter"] <= quarters[7]]; te = df[df["quarter"] > quarters[7]]
probe_cols = [(c, "candidate", "cat") for c in D.CAT_COLS] + [(c, "candidate", "num") for c in D.NUM_COLS] \
    + [(c, "excluded: derived money", "num") for c in D.DERIVED_MONEY] \
    + [(c, "excluded: profit/cost", "num") for c in D.PROFIT_FIELDS] \
    + [("Days for shipping (real)", "excluded: post-placement", "num")]
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
rows = []
for col, group, kind in probe_cols:
    if kind == "cat":
        pre = ColumnTransformer([("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                 encoded_missing_value=-1, min_frequency=200, dtype=float), [col])])
        clf = HistGradientBoostingClassifier(categorical_features=[True], max_iter=60, random_state=D.SEED)
    else:
        pre = ColumnTransformer([("n", "passthrough", [col])])
        clf = HistGradientBoostingClassifier(max_iter=60, random_state=D.SEED)
    m = Pipeline([("pre", pre), ("clf", clf)]).fit(tr, tr[D.TARGET])
    rows.append((col, group, roc_auc_score(te[D.TARGET], m.predict_proba(te)[:, 1])))
probe = pd.DataFrame(rows, columns=["field", "group", "single_feature_auc"]).sort_values("single_feature_auc", ascending=False)
probe.to_csv(OUT / "leakage_probe_single_feature_auc.csv", index=False)

# ---- 2. Rolling origin ------------------------------------------------------------------------
log("rolling origin")
per_origin, pooled = [], []
for q in test_quarters:
    train, test = df[df["quarter"] < q], df[df["quarter"] == q]
    preds = {"order_id": test[D.ORDER_ID].to_numpy(), "quarter": str(q), "y": test[D.TARGET].to_numpy(),
             "row": test.index.to_numpy()}
    for name in MODELS:
        p = D.fit_predict(name, train, test)
        preds[name] = p
        per_origin.append({"test_quarter": str(q), "model": name, "n_train": len(train), **D.metrics(test[D.TARGET], p)})
    pooled.append(pd.DataFrame(preds))
    log("  done", q)
per_origin = pd.DataFrame(per_origin); per_origin.to_csv(OUT / "rolling_origin_per_quarter.csv", index=False)
pooled = pd.concat(pooled, ignore_index=True); pooled.to_parquet(OUT / "rolling_predictions.parquet") if False else None
pooled.to_csv(OUT / "rolling_predictions.csv.gz", index=False)

roll_rows = []
for name in MODELS:
    po = per_origin[per_origin.model == name]
    pm = D.metrics(pooled["y"], pooled[name])
    roll_rows.append({"model": name, "mean_origin_auc": po.roc_auc.mean(), "sd_origin_auc": po.roc_auc.std(),
                      "min_origin_auc": po.roc_auc.min(), "max_origin_auc": po.roc_auc.max(),
                      "pooled_auc": pm["roc_auc"], "pooled_pr_auc": pm["pr_auc"], "pooled_brier": pm["brier"],
                      "pooled_log_loss": pm["log_loss"], "pooled_ece": D.expected_calibration_error(pooled["y"], pooled[name]),
                      "pooled_accuracy@0.5": pm["accuracy@0.5"]})
roll = pd.DataFrame(roll_rows); roll.to_csv(OUT / "rolling_origin_summary.csv", index=False)

# ---- 3. Random-split comparisons (same models, same data) ------------------------------------
log("random splits")
def oof(splitter, groups, names):
    out = {n: np.zeros(len(df)) for n in names}; fold_auc = {n: [] for n in names}
    for tr_i, te_i in splitter.split(df, y, groups):
        tr_, te_ = df.iloc[tr_i], df.iloc[te_i]
        for n in names:
            p = D.fit_predict(n, tr_, te_); out[n][te_i] = p
            fold_auc[n].append(roc_auc_score(y[te_i], p))
    return out, fold_auc
names_cv = ["mode_rule", "lookup", "logreg", "rf", "hgb"]
designs = {"random_grouped_by_order": (StratifiedGroupKFold(5, shuffle=True, random_state=D.SEED), df[D.ORDER_ID].to_numpy()),
           "random_ungrouped_lines": (StratifiedKFold(5, shuffle=True, random_state=D.SEED), None)}
late_q = df["quarter"] >= quarters[4]
cv_rows = []
for dname, (spl, grp) in designs.items():
    o, fa = oof(spl, grp, names_cv)
    for n in names_cv:
        cv_rows.append({"design": dname, "model": n, "mean_fold_auc": np.mean(fa[n]), "sd_fold_auc": np.std(fa[n], ddof=1),
                        "pooled_auc_all_rows": roc_auc_score(y, o[n]),
                        "pooled_auc_2016Q1_on": roc_auc_score(y[late_q], o[n][late_q]),
                        "brier_all_rows": float(np.mean((o[n] - y) ** 2))})
    log("  done", dname)
rr = roll[roll.model.isin(names_cv)]
for _, r in rr.iterrows():
    cv_rows.append({"design": "rolling_origin", "model": r.model, "mean_fold_auc": r.mean_origin_auc,
                    "sd_fold_auc": r.sd_origin_auc, "pooled_auc_all_rows": np.nan, "pooled_auc_2016Q1_on": r.pooled_auc,
                    "brier_all_rows": r.pooled_brier})
cv = pd.DataFrame(cv_rows); cv.to_csv(OUT / "validation_design_comparison.csv", index=False)

# ---- 4. Leakage demonstration (diagnostic only): add actual shipping days --------------------
log("leakage demonstration")
leak = []
for q in test_quarters:
    train, test = df[df["quarter"] < q], df[df["quarter"] == q]
    leak.append(pd.DataFrame({"y": test[D.TARGET].to_numpy(),
                              "p": D.fit_predict("hgb", train, test, extra_num=["Days for shipping (real)"])}))
leak = pd.concat(leak); summary["leaky_demo_pooled_auc"] = float(roc_auc_score(leak.y, leak.p))

# ---- 5. Order-clustered bootstrap for AUC differences ----------------------------------------
log("bootstrap")
rng = np.random.default_rng(D.SEED)
oid = pooled["order_id"].to_numpy(); uniq, inv = np.unique(oid, return_inverse=True)
order_rows = [np.flatnonzero(inv == k) for k in range(len(uniq))]
yy = pooled["y"].to_numpy(); boots = []
for b in range(300):
    pick = rng.integers(0, len(uniq), len(uniq))
    idx = np.concatenate([order_rows[k] for k in pick])
    row = {m: roc_auc_score(yy[idx], pooled[m].to_numpy()[idx]) for m in ["mode_rule", "lookup", "logreg", "rf", "hgb"]}
    boots.append(row)
boots = pd.DataFrame(boots)
ci = []
for m in ["lookup", "logreg", "rf", "hgb"]:
    d = boots[m] - boots["mode_rule"]
    ci.append({"comparison": f"{m} minus mode_rule", "auc_diff": roll.set_index("model").loc[m, "pooled_auc"] - roll.set_index("model").loc["mode_rule", "pooled_auc"],
               "ci_low": d.quantile(.025), "ci_high": d.quantile(.975)})
for a, b_ in [("rf", "hgb"), ("rf", "logreg"), ("hgb", "logreg"), ("rf", "lookup"), ("hgb", "lookup"), ("lookup", "logreg")]:
    d = boots[a] - boots[b_]
    ci.append({"comparison": f"{a} minus {b_}", "auc_diff": roll.set_index("model").loc[a, "pooled_auc"] - roll.set_index("model").loc[b_, "pooled_auc"],
               "ci_low": d.quantile(.025), "ci_high": d.quantile(.975)})
pd.DataFrame(ci).to_csv(OUT / "bootstrap_auc_differences.csv", index=False)

# ---- 6. Calibration (reliability) and subgroup checks ----------------------------------------
log("calibration + subgroups")
rel = []
for m in ["mode_rule", "lookup", "logreg", "rf", "hgb"]:
    bins = pd.cut(pooled[m], np.linspace(0, 1, 11), include_lowest=True)
    g = pooled.groupby(bins, observed=True).agg(mean_pred=(m, "mean"), obs_rate=("y", "mean"), n=("y", "size")).reset_index(drop=True)
    g.insert(0, "model", m); rel.append(g)
pd.concat(rel).to_csv(OUT / "reliability_bins.csv", index=False)
meta = df.loc[pooled["row"], ["Shipping Mode", "Market", "Customer Segment", "Type"]].reset_index(drop=True)
best = roll.set_index("model").loc[["logreg", "rf", "hgb"], "pooled_auc"].idxmax(); summary["best_model_pooled_auc"] = best
sub = []
for col in ["Shipping Mode", "Market", "Customer Segment", "Type"]:
    for lvl, idx in meta.groupby(col).groups.items():
        idx = np.asarray(list(idx))
        if pooled.loc[idx, "y"].nunique() < 2: continue
        sub.append({"group": col, "level": lvl, "n": len(idx), "late_rate": pooled.loc[idx, "y"].mean(),
                    f"auc_{best}": roc_auc_score(pooled.loc[idx, "y"], pooled.loc[idx, best]),
                    "auc_mode_rule": roc_auc_score(pooled.loc[idx, "y"], pooled.loc[idx, "mode_rule"]) if pooled.loc[idx, "mode_rule"].nunique() > 1 else np.nan,
                    "auc_lookup": roc_auc_score(pooled.loc[idx, "y"], pooled.loc[idx, "lookup"]) if pooled.loc[idx, "lookup"].nunique() > 1 else np.nan})
pd.DataFrame(sub).to_csv(OUT / "subgroup_auc.csv", index=False)

# segment rates that explain where predictability comes from (whole file, descriptive)
df["ordered_after_noon"] = (df["order_hour"] >= 12).astype(int)
(df.groupby(["Shipping Mode", "ordered_after_noon"])[D.TARGET].agg(late_rate="mean", n="size").reset_index()
   .to_csv(OUT / "segment_rates_mode_by_noon.csv", index=False))
(df.groupby(["Shipping Mode", "Type"])[D.TARGET].agg(late_rate="mean", n="size").reset_index()
   .to_csv(OUT / "segment_rates_mode_by_type.csv", index=False))
summary["pooled_test_rows"] = int(len(pooled)); summary["pooled_test_orders"] = int(len(uniq))
json.dump(summary, open(OUT / "summary.json", "w"), indent=2)
log("finished")
