# Predicting Late Delivery at Order Placement (ANLY 530, KA1)

**Research question.** Using only information available when an order is placed, how well can a model predict late delivery, and do discrimination and calibration hold under time-ordered (rolling-origin) validation rather than a random split?

**Status.** Milestone 2 (research execution and preliminary findings). Milestone 1 materials (protocol, exploratory audit) are retained. Calibration, the cost-based threshold analysis, tuning and permutation importance are planned for the final paper.

## Headline results (rolling origin, 2016Q1 to 2018Q1, 117,869 order lines)
| Model | Pooled ROC-AUC |
|---|---|
| Majority rate | 0.497 |
| Shipping-mode rule | 0.726 |
| Mode x order-hour x payment-type lookup | 0.771 |
| Logistic regression | 0.739 |
| Random forest | 0.767 |
| Gradient boosting | 0.761 |

Random splits that do not group order lines inflate AUC to about 0.84 for tree models; splits grouped by order match rolling origin. Full tables are in `results/`.

## Data
DataCo Smart Supply Chain dataset (Constante et al., 2019), https://doi.org/10.17632/8gx2fvg2k6.5

The raw file is **not** stored here. Download it from Mendeley Data, check the license terms, and place it at:

    data/DataCoSupplyChainDataset.csv

(`data/` is git-ignored. The file is latin-1 encoded; the code handles this.)

## Environment
Python 3.10 or newer.

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Reproduce
    python scripts/run_milestone2.py    # about 6 minutes on 2 CPU cores; writes results/*.csv
    python scripts/make_figures.py      # writes figures/*.png
    jupyter notebook notebooks/02_milestone2_results.ipynb

`scripts/run_milestone2.py` also writes `results/rolling_predictions.csv.gz` (row-level predictions). That file is git-ignored and should not be shared until the dataset license has been confirmed.

## Contents
- `src/dataco.py`: feature contract, leakage exclusions, pipelines, baselines, metrics.
- `scripts/run_milestone2.py`: leakage probes, rolling-origin validation, random-split comparisons, bootstrap intervals, reliability and subgroup checks.
- `scripts/make_figures.py`: report figures.
- `notebooks/01_exploratory_audit.ipynb`: Milestone 1 data audit.
- `notebooks/02_milestone2_results.ipynb`: results tables and figures (executed).
- `results/`: aggregated results tables; `figures/`: PNG figures.

## Method notes
- Seed 42 for all randomness; time-ordered splits are defined by calendar quarter and are deterministic.
- All rows of an order stay in the same split (grouped splits). Every order has one outcome across its lines.
- Preprocessing sits inside scikit-learn pipelines fitted on training rows only.
- Excluded fields: actual shipping days, shipping date, delivery status, order status (post-placement); sales, order item total, sales per customer (exact functions of price, quantity, discount); profit fields (cost basis undocumented); identifiers and personal fields.
- The lookup baseline's structure (noon cut-off, payment type) was identified by exploring the full file, so its comparison with the models is optimistic. The final study will select it inside training windows.

## Contribution
Individual project by Koushik Dutta.

## Reference
Constante, F., Silva, F., & Pereira, A. (2019). *DataCo smart supply chain for big data analysis* (Version 5) [Data set]. Mendeley Data. https://doi.org/10.17632/8gx2fvg2k6.5
