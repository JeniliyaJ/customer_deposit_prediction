"""
Train the final model and save everything the API needs into model/bank_model.pkl

Run:  python train_model.py
(bank-additional-full.csv indha folder la, illa mele irukkura folder la irukkanum)
"""
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
OUT_PATH = HERE / "model" / "bank_model.pkl"
RANDOM_STATE = 42

CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
               "contact", "month", "day_of_week", "poutcome"]
EDU_ORDER = ["illiterate", "basic.4y", "basic.6y", "basic.9y", "high.school",
             "professional.course", "university.degree"]
MONTH_ORDER = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
DAY_ORDER = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def find_csv() -> Path:
    candidates = []
    if len(sys.argv) > 1:
        candidates.append(Path(sys.argv[1]))
    name = "bank-additional-full.csv"
    candidates += [Path(name), HERE / name, HERE.parent / name, HERE / "data" / name]
    for c in candidates:
        if c.exists():
            return c
    sys.exit("bank-additional-full.csv kidaikkala. Idha indha folder la vechu thirumba run pannunga, "
             "illa: python train_model.py <path-to-csv>")


def ordered(values, order):
    """Known order la sort pannu, 'unknown' kadaisi la."""
    vals = set(values)
    out = [v for v in order if v in vals]
    out += sorted(v for v in vals if v not in order and v != "unknown")
    if "unknown" in vals:
        out.append("unknown")
    return out


def main():
    t0 = time.time()
    csv_path = find_csv()
    print("Data:", csv_path)

    # ---------- 1. Preprocessing (munnadi pannina adhe steps) ----------
    df = pd.read_csv(csv_path, sep=";").drop_duplicates().reset_index(drop=True)
    df["y"] = (df["y"] == "yes").astype(int)
    df["previously_contacted"] = (df["pdays"] != 999).astype(int)
    # duration = leakage, emp.var.rate / nr.employed = euribor3m oda highly correlated
    df = df.drop(columns=["pdays", "emp.var.rate", "nr.employed", "duration"])

    X, y = df.drop(columns=["y"]), df["y"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    num_cols = ["age", "cons.price.idx", "cons.conf.idx", "euribor3m"]
    skewed_cols = ["campaign", "previous"]
    binary_cols = ["previously_contacted"]

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("skewed", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                             ("scale", StandardScaler())]), skewed_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), CATEGORICAL),
        ("bin", "passthrough", binary_cols),
    ])

    # Tuning la kidaicha best settings (HistGradientBoosting)
    model = HistGradientBoostingClassifier(
        class_weight="balanced", learning_rate=0.0616, max_iter=140, max_leaf_nodes=36,
        min_samples_leaf=24, l2_regularization=7.26, random_state=RANDOM_STATE)
    pipeline = Pipeline([("prep", preprocessor), ("model", model)])

    # ---------- 2. Threshold + calibration (TRAIN CV predictions la) ----------
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(clone(pipeline), X_train, y_train, cv=cv, method="predict_proba")[:, 1]

    prec, rec, thr = precision_recall_curve(y_train, oof)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    threshold = float(thr[np.argmax(f1[:-1])])

    table = []
    for t in np.arange(0.10, 0.91, 0.05):
        pred = oof >= t
        table.append({"threshold": round(float(t), 2),
                      "precision": round(float(precision_score(y_train, pred, zero_division=0)), 3),
                      "recall": round(float(recall_score(y_train, pred)), 3),
                      "f1": round(float(f1_score(y_train, pred)), 3),
                      "pct_called": round(float(pred.mean() * 100), 1)})

    # Score decile -> nijama evlo % subscribe pannaanga (model score = probability illa, class_weight balanced)
    edges = np.quantile(oof, np.linspace(0, 1, 11))
    edges[0], edges[-1] = 0.0, 1.0
    bin_idx = np.clip(np.searchsorted(edges, oof, side="right") - 1, 0, 9)
    rates = [float(y_train.to_numpy()[bin_idx == b].mean()) for b in range(10)]

    # ---------- 3. Final fit + TEST evaluation ----------
    pipeline.fit(X_train, y_train)
    proba = pipeline.predict_proba(X_test)[:, 1]
    pred = proba >= threshold
    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 3),
        "pr_auc": round(float(average_precision_score(y_test, proba)), 3),
        "precision": round(float(precision_score(y_test, pred)), 3),
        "recall": round(float(recall_score(y_test, pred)), 3),
        "f1": round(float(f1_score(y_test, pred)), 3),
        "test_rows": int(len(y_test)),
    }

    imp = permutation_importance(pipeline, X_test, y_test, scoring="roc_auc",
                                 n_repeats=5, random_state=RANDOM_STATE, n_jobs=1)
    importance = {c: round(float(v), 4) for c, v in
                  sorted(zip(X_test.columns, imp.importances_mean), key=lambda kv: -kv[1])}

    # ---------- 4. Meta (API / UI ku thevaiyaanadhu) ----------
    options = {
        "job": ordered(X["job"].unique(), []),
        "marital": ordered(X["marital"].unique(), []),
        "education": ordered(X["education"].unique(), EDU_ORDER),
        "default": ordered(X["default"].unique(), ["no", "yes"]),
        "housing": ordered(X["housing"].unique(), ["no", "yes"]),
        "loan": ordered(X["loan"].unique(), ["no", "yes"]),
        "contact": ordered(X["contact"].unique(), []),
        "month": ordered(X["month"].unique(), MONTH_ORDER),
        "day_of_week": ordered(X["day_of_week"].unique(), DAY_ORDER),
        "poutcome": ordered(X["poutcome"].unique(), ["success", "failure", "nonexistent"]),
    }

    def rng(col):
        return {"min": float(X[col].min()), "max": float(X[col].max()), "median": float(X[col].median())}

    meta = {
        "model_name": "HistGradientBoosting (tuned)",
        "threshold": round(threshold, 4),
        "base_rate": round(float(y.mean()), 4),
        "rows": int(len(df)),
        "metrics": metrics,
        "options": options,
        "ranges": {"age": rng("age"), "campaign": rng("campaign"), "previous": rng("previous"),
                   "euribor3m": rng("euribor3m"), "cons_price_idx": rng("cons.price.idx"),
                   "cons_conf_idx": rng("cons.conf.idx")},
        # Ovvoru month oda typical economy (what-if chart ku). Data la month and economy romba connected.
        "month_economy": {
            m: {"euribor3m": float(g["euribor3m"].median()),
                "cons_price_idx": float(g["cons.price.idx"].median()),
                "cons_conf_idx": float(g["cons.conf.idx"].median())}
            for m, g in X.groupby("month")},
        "importance": importance,
        "threshold_table": table,
        "calibration": {"edges": [float(e) for e in edges], "rates": rates},
        "sklearn_version": sklearn.__version__,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "threshold": threshold, "meta": meta}, OUT_PATH)

    print(f"Threshold: {threshold:.3f} | Base rate: {meta['base_rate']:.3f}")
    print("Test metrics:", metrics)
    print("Top features:", list(importance.items())[:5])
    print(f"Saved -> {OUT_PATH}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()