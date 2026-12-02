# Predicting Late Delivery at Order Placement (ANLY 530, KA2 final research project)

**Research questions.**
1. Using only information available when an order is placed, how well can late delivery be predicted, relative to transparent baselines, under time-ordered validation?
2. How much does a random split overstate performance relative to rolling-origin validation, and does the overstatement come from time ordering or from dependence among lines of one order?
3. After calibration, are predicted probabilities reliable enough to support a cost-based flagging threshold, and does flagging beat trivial policies?

**Status.** Final paper. The manuscript is in `manuscript/final_paper.docx`. Milestone 1 (protocol, audit) and Milestone 2 (first results) are retained.

## Headline results (rolling origin, 2016Q1 to 2018Q1; 117,869 test lines from 44,848 orders)
| Model | Pooled ROC-AUC |
|---|---|
| Majority rate | 0.497 |
| Shipping-mode rule | 0.726 |
| Hand-chosen lookup (keys found on full file; optimistic) | 0.771 |
| Rule tree (depth chosen inside each training window) | 0.768 |
| Random forest (tuned) | 0.767 |
| Gradient boosting (tuned) | 0.765 |
| Logistic regression (tuned) | 0.740 |

Random splits that do not group lines by order inflate AUC of flexible models by about 0.07 to 0.08; order-grouped random splits match rolling origin. Isotonic calibration lowers expected calibration error by about three quarters, but at an assumed cost ratio of 2 the best policy is only about 5.6% cheaper than flagging every order.

## Key figures
**Rolling-origin ROC-AUC by test quarter**

![Rolling-origin ROC-AUC by test quarter](figures/fig7_rolling_final.png)

**Random versus time-ordered validation**

![Pooled ROC-AUC under three validation designs](figures/fig2_validation_designs.png)

**What drives predictions (permutation importance on held-out quarters)**

![Permutation importance](figures/fig6_permutation_importance.png)

**Calibration before and after**

![Reliability before and after calibration](figures/fig4_calibration.png)

**Expected cost against flagging threshold (cost ratio 2)**

![Cost curve](figures/fig5_cost_curve.png)

## Data
DataCo Smart Supply Chain dataset (Constante et al., 2019), https://doi.org/10.17632/8gx2fvg2k6.5. Not stored here; see `data/README.md` for how to obtain it and where to place it.

## Environment
Tested with Python 3.13, scikit-learn 1.9.1, pandas 3.0.5, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2 (Python 3.10+ should work).

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Reproduce (run from the repository root, in this order)
    python scripts/run_milestone2.py       # about 6 min on 2 cores: baselines, random-split designs, leakage probes
    python scripts/run_final.py            # about 11 min: tuning, calibration, rule tree, cost analysis, permutation importance
    python scripts/final_supplement.py     # calibration contrasts, segment AUC, tree leaves
    python scripts/make_figures.py         # Milestone 2 figures
    python scripts/make_final_figures.py   # final-paper figures
    jupyter notebook notebooks/03_final_results.ipynb

The scripts write tables to `results/` and figures to `figures/`. Row-level predictions (`results/*_predictions.csv.gz`) are written by the scripts but are git-ignored and should not be shared until the dataset license has been confirmed.

## Contents
- `src/dataco.py`: feature contract, leakage exclusions, pipelines, baselines, rule tree, calibration helpers, metrics.
- `scripts/`: experiments (`run_milestone2.py`, `run_final.py`, `final_supplement.py`) and figure builders.
- `notebooks/`: `01_exploratory_audit.ipynb` (Milestone 1), `02_milestone2_results.ipynb`, `03_final_results.ipynb` (executed; read the aggregated results).
- `results/`: aggregated tables (`final_*.csv` are the final-paper results); `figures/`: PNG figures.
- `manuscript/final_paper.docx`: final paper.

## Method notes and known limitations
- Seed 42 for all randomness. Time-ordered splits are defined by calendar quarter and are deterministic. No nondeterminism was identified (random forest uses `n_jobs=2` with a fixed seed).
- All rows of an order stay together in every split; every order has one outcome across its lines.
- Preprocessing sits inside scikit-learn pipelines fitted on training rows only. Tuning and calibration use the last 25% (by order timestamp) of each training window.
- Excluded fields: actual shipping days, shipping date, delivery status, order status (post-placement); sales, order item total, sales per customer (exact functions of price, quantity, discount); profit fields (undocumented cost basis); identifiers and personal fields.
- The hand-chosen lookup's keys (noon cut-off, payment type) were found by exploring the full file, so its comparison is optimistic; the rule tree selects its structure inside each window.
- The data look rule-generated (some cells are deterministic) and may be synthetic; one company; the cost ratio is assumed.

## Contribution
Individual project by Koushik Dutta.

## Reference
Constante, F., Silva, F., & Pereira, A. (2019). *DataCo smart supply chain for big data analysis* (Version 5) [Data set]. Mendeley Data. https://doi.org/10.17632/8gx2fvg2k6.5
