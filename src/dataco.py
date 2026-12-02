"""Leakage-safe feature contract, models and metrics for the DataCo late-delivery study.

All randomness uses SEED = 42. Every preprocessing step lives inside a scikit-learn
Pipeline so it is fitted on training rows only.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             log_loss, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 42
TARGET = "Late_delivery_risk"
ORDER_ID = "Order Id"
DATE_COL = "order date (DateOrders)"

# ---- Feature contract: fields known when the order is placed -------------------------
CAT_COLS = ["Type", "Shipping Mode", "Category Name", "Customer Segment", "Department Name",
            "Market", "Order Region", "Order Country", "Customer State", "Order State",
            "Product Name"]
NUM_COLS = ["Days for shipment (scheduled)", "Order Item Quantity", "Product Price",
            "Order Item Discount", "Order Item Discount Rate",
            "order_hour", "order_dow", "order_month", "order_dom", "Latitude", "Longitude"]
# Post-placement fields: excluded from every model (used only in the leakage demonstration)
POST_PLACEMENT = ["Days for shipping (real)", "shipping date (DateOrders)",
                  "Delivery Status", "Order Status"]
# Excluded as derived or unverified at placement
DERIVED_MONEY = ["Sales", "Order Item Total", "Sales per customer"]          # exact functions of price, quantity, discount
PROFIT_FIELDS = ["Benefit per order", "Order Profit Per Order", "Order Item Profit Ratio"]  # cost basis undocumented
IDENTIFIERS = ["Customer Email", "Customer Password", "Customer Fname", "Customer Lname",
               "Customer Street", "Customer Id", "Order Customer Id", "Order Item Id",
               "Order Item Cardprod Id", "Product Card Id", "Product Category Id",
               "Category Id", "Department Id", "Product Image", "Customer Zipcode",
               "Order Zipcode", "Product Description"]
LOW_VALUE = ["Order City", "Customer City", "Customer Country", "Product Status"]  # sparse or constant


def load(path):
    df = pd.read_csv(path, encoding="latin-1")
    d = pd.to_datetime(df[DATE_COL])
    df["order_date"] = d
    df["quarter"] = d.dt.to_period("Q")
    df["order_hour"], df["order_dow"] = d.dt.hour, d.dt.dayofweek
    df["order_month"], df["order_dom"] = d.dt.month, d.dt.day
    return df.reset_index(drop=True)


def _num_pipe(scale):
    return StandardScaler() if scale else "passthrough"


def make_model(name, extra_num=(), **params):
    """Return an unfitted Pipeline. name in {'logreg', 'rf', 'hgb'}.
    `params` override the default hyperparameters (used by the tuning in scripts/run_final.py)."""
    num = list(NUM_COLS) + list(extra_num)
    if name == "logreg":
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200), CAT_COLS),
            ("num", StandardScaler(), num)])
        clf = LogisticRegression(**{"C": 1.0, "max_iter": 500, "random_state": SEED, **params})
    else:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                             encoded_missing_value=-1, min_frequency=200, dtype=float)
        pre = ColumnTransformer([("cat", enc, CAT_COLS), ("num", "passthrough", num)])
        if name == "rf":
            clf = RandomForestClassifier(**{"n_estimators": 100, "min_samples_leaf": 50, "max_features": "sqrt",
                                            "n_jobs": 2, "random_state": SEED, **params})
        elif name == "hgb":
            mask = [True] * len(CAT_COLS) + [False] * len(num)
            clf = HistGradientBoostingClassifier(**{"categorical_features": mask, "max_iter": 200,
                                                    "learning_rate": 0.1, "max_leaf_nodes": 31,
                                                    "min_samples_leaf": 100, "l2_regularization": 1.0,
                                                    "random_state": SEED, **params})
        else:
            raise ValueError(name)
    return Pipeline([("pre", pre), ("clf", clf)])


class MajorityBaseline:
    """Predicts the training late rate for every row."""
    def fit(self, X, y):
        self.p_ = float(np.mean(y)); return self
    def predict_proba1(self, X):
        return np.full(len(X), self.p_)


class ModeRuleBaseline:
    """Predicts the empirical late rate of each shipping mode seen in training."""
    def fit(self, X, y):
        s = pd.Series(np.asarray(y)).groupby(X["Shipping Mode"].values).mean()
        self.rates_, self.p_ = s.to_dict(), float(np.mean(y)); return self
    def predict_proba1(self, X):
        return X["Shipping Mode"].map(self.rates_).fillna(self.p_).to_numpy()


class LookupBaseline:
    """Transparent three-key lookup: empirical late rate by (shipping mode, ordered at/after noon, payment type).
    Falls back to the shipping-mode rate, then the overall rate, for unseen cells."""
    @staticmethod
    def _key(X):
        return list(zip(X["Shipping Mode"], (X["order_hour"] >= 12).astype(int), X["Type"]))
    def fit(self, X, y):
        yy = pd.Series(np.asarray(y)); k = self._key(X)
        self.cell_ = yy.groupby(pd.Series(k, index=yy.index)).mean().to_dict()
        self.mode_ = yy.groupby(X["Shipping Mode"].values).mean().to_dict(); self.p_ = float(yy.mean()); return self
    def predict_proba1(self, X):
        return np.array([self.cell_.get(k, self.mode_.get(k[0], self.p_)) for k in self._key(X)])


def fit_predict(name, train, test, extra_num=()):
    """Fit on `train` rows, return P(late) for `test` rows."""
    y = train[TARGET].to_numpy()
    if name == "majority":
        return MajorityBaseline().fit(train, y).predict_proba1(test)
    if name == "mode_rule":
        return ModeRuleBaseline().fit(train, y).predict_proba1(test)
    if name == "lookup":
        return LookupBaseline().fit(train, y).predict_proba1(test)
    m = make_model(name, extra_num).fit(train, y)
    return m.predict_proba(test)[:, 1]


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    out = {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
           "brier": brier_score_loss(y, p), "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
           "accuracy@0.5": accuracy_score(y, p >= 0.5), "n": len(y), "late_rate": y.mean()}
    return out


def expected_calibration_error(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return ece


# ---- Final-paper additions ---------------------------------------------------------------------
from sklearn.tree import DecisionTreeClassifier

TREE_CAT = ["Type", "Shipping Mode", "Customer Segment", "Market", "Department Name"]
TREE_NUM = ["Days for shipment (scheduled)", "order_hour", "order_dow", "order_month", "order_dom",
            "Order Item Quantity", "Product Price", "Order Item Discount Rate"]


def make_tree(max_depth, min_samples_leaf=200):
    """Depth-limited decision tree on low-cardinality fields; structure is learned inside each training window."""
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200), TREE_CAT),
        ("num", "passthrough", TREE_NUM)])
    clf = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=SEED)
    return Pipeline([("pre", pre), ("clf", clf)])


def split_window(window, frac=0.75):
    """Chronological split of a training window: first `frac` of rows (by order timestamp) to fit,
    the remainder to tune and calibrate. All lines of an order share one timestamp, so no order is split."""
    cut = window["order_date"].quantile(frac)
    return window[window["order_date"] <= cut], window[window["order_date"] > cut]


def platt_fit(p, y):
    """Platt scaling: logistic regression on the logit of the raw probability."""
    from sklearn.linear_model import LogisticRegression as LR
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    m = LR(C=1e6, max_iter=1000).fit(z, y)
    return lambda q: m.predict_proba(np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6))).reshape(-1, 1))[:, 1]


def isotonic_fit(p, y):
    from sklearn.isotonic import IsotonicRegression
    m = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)
    return m.predict
