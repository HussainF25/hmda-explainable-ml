"""Model experiments: interpretable baseline vs three black-box models.

Uses only methods from the course outline:
* GridSearchCV with small explicit grids (no randomised search).
* pd.get_dummies for one-hot encoding of the baseline.
  The dummy columns are fixed from the training set and the test set is
  reindexed to the same columns. StandardScaler runs inside a Pipeline, so it
  is refitted on each CV training fold.
* No class weights. Metrics: ROC-AUC, PR-AUC, log loss, accuracy, precision,
  recall, F1.
* The decision threshold is chosen on out-of-fold training predictions from a
  manual 5-fold StratifiedKFold loop (never on the test set).

The 80/20 stratified split keeps the test set untouched until the end. Every
grid configuration is logged to MLflow (experiments/mlflow.db) and exported to
experiments/cv_results_<model>.csv. The final black-box model is the one with
the best mean CV ROC-AUC; it is refitted on the full training set and
evaluated once on the test set.

Run:  python -m src.train
"""
from __future__ import annotations

import json
import platform
import time
import warnings

import joblib
import mlflow
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, log_loss,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from . import config as C
from .data import load_modelling_table, split

warnings.filterwarnings("ignore")
LOG_COLS = ["loan_amount", "income", "property_value"]
SCORING = {"roc_auc": "roc_auc", "average_precision": "average_precision",
           "neg_log_loss": "neg_log_loss", "f1": "f1"}
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=C.RANDOM_STATE)


# --------------------------------------------------------------------------- baseline features
def lr_design(X: pd.DataFrame, columns: list | None = None) -> pd.DataFrame:
    """Design matrix for logistic regression: log1p money columns + pd.get_dummies.

    `columns` fixes the dummy columns to those seen in the training set; any
    other frame (test set, new input) is reindexed to them, so train and test
    always have identical columns and no information flows from test to train.
    """
    Z = X[C.FEATURES].copy()
    for c in LOG_COLS:
        Z[c] = np.log1p(Z[c])
    Z = pd.get_dummies(Z, columns=C.CATEGORICAL_FEATURES, drop_first=True, dtype=float)
    if columns is not None:
        Z = Z.reindex(columns=columns, fill_value=0.0)
    return Z


class DummyLogReg:
    """Logistic-regression baseline that takes the raw 23 features.

    Wraps the fitted Pipeline(StandardScaler, LogisticRegression) together with
    the training-set dummy columns, so evaluation can call predict_proba(X).
    """

    def __init__(self, pipeline, columns):
        self.pipeline, self.columns = pipeline, list(columns)

    def predict_proba(self, X):
        return self.pipeline.predict_proba(lr_design(X, self.columns))


GRIDS = {
    "logistic_regression": dict(
        estimator=Pipeline([("scale", StandardScaler()),
                            ("clf", LogisticRegression(max_iter=5000))]),
        params={"clf__C": [0.001, 0.01, 0.1, 1, 10, 100]}),
    "random_forest": dict(
        estimator=RandomForestClassifier(n_jobs=-1, random_state=C.RANDOM_STATE),
        params={"n_estimators": [200, 400], "max_depth": [8, 12, 16, None]}),
    "xgboost": dict(
        estimator=XGBClassifier(tree_method="hist", n_jobs=-1, eval_metric="logloss",
                                random_state=C.RANDOM_STATE),
        params={"n_estimators": [300, 600], "max_depth": [3, 5, 7], "learning_rate": [0.05, 0.1]}),
    "lightgbm": dict(
        estimator=LGBMClassifier(n_jobs=-1, random_state=C.RANDOM_STATE, verbose=-1),
        params={"n_estimators": [300, 600], "max_depth": [4, 6, 8], "learning_rate": [0.05, 0.1]}),
}


def metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "log_loss": log_loss(y, p), "accuracy": accuracy_score(y, yhat),
            "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat), "f1": f1_score(y, yhat)}


def best_f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.clip(pr + rc, 1e-12, None)
    return float(th[int(np.nanargmax(f1[:-1]))])


def oof_probabilities(estimator, X, y):
    """Out-of-fold P(denied) for every training row, via a manual StratifiedKFold loop."""
    X, y = X.reset_index(drop=True), pd.Series(y).reset_index(drop=True)
    oof = np.zeros(len(X))
    for tr_idx, va_idx in CV.split(X, y):
        m = clone(estimator).fit(X.iloc[tr_idx], y.iloc[tr_idx])
        oof[va_idx] = m.predict_proba(X.iloc[va_idx])[:, 1]
    return oof


def bootstrap_auc_diff(y, p_a, p_b, n=1000, seed=C.RANDOM_STATE):
    rng = np.random.default_rng(seed)
    y = np.asarray(y); diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        diffs.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    return float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def to_py(v):
    return v.item() if isinstance(v, (np.floating, np.integer)) else v


def main():
    for d in (C.EXPERIMENTS, C.ARTIFACTS, C.PROCESSED):
        d.mkdir(exist_ok=True, parents=True)

    df, log = load_modelling_table(return_log=True)
    X_tr, X_te, y_tr, y_te = split(df)
    X_tr.assign(**{C.TARGET: y_tr}).to_csv(C.PROCESSED / "train.csv", index=False)
    X_te.assign(**{C.TARGET: y_te}).to_csv(C.PROCESSED / "test.csv", index=False)
    pd.DataFrame(log, columns=["step", "rows_remaining"]).to_csv(C.EXPERIMENTS / "cleaning_log.csv", index=False)
    print(f"train {X_tr.shape}, test {X_te.shape}, denial rate train {y_tr.mean():.3f} test {y_te.mean():.3f}")

    # Baseline design matrices: dummy columns fixed from the training set
    Z_tr = lr_design(X_tr)
    lr_columns = list(Z_tr.columns)

    db = C.EXPERIMENTS / "mlflow.db"
    if db.exists():
        db.unlink()  # one clean experiment record per full run
    mlflow.set_tracking_uri(f"sqlite:///{db}")
    mlflow.set_experiment("hmda_denial_prediction")

    summary, fitted = [], {}
    for name, spec in GRIDS.items():
        t0 = time.time()
        X_fit = Z_tr if name == "logistic_regression" else X_tr
        search = GridSearchCV(spec["estimator"], spec["params"], scoring=SCORING, refit="roc_auc",
                              cv=CV, n_jobs=4 if name == "logistic_regression" else 1)
        search.fit(X_fit, y_tr)
        elapsed = time.time() - t0
        res = pd.DataFrame(search.cv_results_)
        res["params"] = res["params"].apply(lambda d: {k: to_py(v) for k, v in d.items()})
        keep = ["params"] + [c for c in res.columns if c.startswith(("mean_test_", "std_test_", "rank_test_roc"))] + ["mean_fit_time"]
        res[keep].sort_values("rank_test_roc_auc").to_csv(C.EXPERIMENTS / f"cv_results_{name}.csv", index=False)

        b = search.best_index_
        with mlflow.start_run(run_name=f"{name}_grid"):
            mlflow.set_tags({"model_family": name, "search": "GridSearchCV", "cv": "5-fold stratified"})
            for i, row in res.iterrows():
                with mlflow.start_run(run_name=f"{name}_cfg{i:02d}", nested=True):
                    mlflow.log_params({k: str(v) if v is None else v for k, v in row["params"].items()})
                    mlflow.log_metrics({f"cv_{m}": row[f"mean_test_{m}"] for m in SCORING})
                    mlflow.log_metrics({f"cv_{m}_std": row[f"std_test_{m}"] for m in SCORING})
            mlflow.log_params({f"best_{k}": str(v) if v is None else v for k, v in search.best_params_.items()})
            mlflow.log_metrics({f"best_cv_{m}": res.loc[b, f"mean_test_{m}"] for m in SCORING})
            mlflow.log_metric("search_seconds", elapsed)

        summary.append({"model": name, "cv_roc_auc": res.loc[b, "mean_test_roc_auc"],
                        "cv_roc_auc_std": res.loc[b, "std_test_roc_auc"],
                        "cv_pr_auc": res.loc[b, "mean_test_average_precision"],
                        "cv_log_loss": -res.loc[b, "mean_test_neg_log_loss"],
                        "cv_f1@0.5": res.loc[b, "mean_test_f1"],
                        "n_configs": len(res), "search_minutes": elapsed / 60,
                        "best_params": json.dumps({k: to_py(v) for k, v in search.best_params_.items()})})
        fitted[name] = (DummyLogReg(search.best_estimator_, lr_columns) if name == "logistic_regression"
                        else search.best_estimator_)
        print(f"{name:20s} CV AUC {summary[-1]['cv_roc_auc']:.4f} ± {summary[-1]['cv_roc_auc_std']:.4f} "
              f"({len(res)} configs, {elapsed/60:.1f} min)")

    summ = pd.DataFrame(summary)
    summ.to_csv(C.EXPERIMENTS / "model_comparison_cv.csv", index=False)

    black_box = summ[summ.model != "logistic_regression"].sort_values("cv_roc_auc", ascending=False)
    final_name = black_box.iloc[0]["model"]
    final = fitted[final_name]

    # Thresholds from out-of-fold training predictions (manual StratifiedKFold loop)
    thresholds = {}
    for name, est in fitted.items():
        if name == "logistic_regression":
            oof = oof_probabilities(est.pipeline, Z_tr, y_tr)
        else:
            oof = oof_probabilities(est, X_tr, y_tr)
        thresholds[name] = best_f1_threshold(y_tr.to_numpy(), oof)
    thr = thresholds[final_name]

    test_rows, probs = [], {}
    for name, est in fitted.items():
        p = est.predict_proba(X_te)[:, 1]
        probs[name] = p
        test_rows.append({"model": name, "threshold": "0.5", **metrics(y_te, p, 0.5)})
        test_rows.append({"model": name, "threshold": f"F1-opt OOF ({thresholds[name]:.2f})",
                          **metrics(y_te, p, thresholds[name])})
    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(C.EXPERIMENTS / "test_metrics.csv", index=False)

    diff, lo, hi = bootstrap_auc_diff(y_te.to_numpy(), probs[final_name], probs["logistic_regression"])

    with mlflow.start_run(run_name=f"FINAL_{final_name}"):
        mlflow.set_tags({"stage": "final", "model_family": final_name})
        mlflow.log_params({k: v for k, v in final.get_params().items() if k in GRIDS[final_name]["params"]})
        mlflow.log_param("decision_threshold", thr)
        for r in test_rows:
            if r["model"] == final_name:
                tag = "05" if r["threshold"] == "0.5" else "opt"
                mlflow.log_metrics({f"test_{k}_{tag}": v for k, v in r.items() if k not in ("model", "threshold")})
        mlflow.log_metrics({"test_auc_gain_vs_logreg": diff, "test_auc_gain_ci_low": lo, "test_auc_gain_ci_high": hi})

    joblib.dump(final, C.ARTIFACTS / "model.joblib")
    joblib.dump({"pipeline": fitted["logistic_regression"].pipeline, "dummy_columns": lr_columns},
                C.ARTIFACTS / "baseline_logreg.joblib")
    meta = {
        "final_model": final_name,
        "best_params": json.loads(summ.set_index("model").loc[final_name, "best_params"]),
        "features": C.FEATURES, "numeric_features": C.NUMERIC_FEATURES,
        "categorical_features": C.CATEGORICAL_FEATURES,
        "target": "P(denied)", "class_names": C.CLASS_NAMES,
        "decision_threshold_f1_oof": thr,
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)), "denial_rate_train": float(y_tr.mean()),
        "n_grid_configs": int(summ.n_configs.sum()),
        "test_auc_gain_vs_logreg": {"mean": diff, "ci95": [lo, hi]},
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "xgboost": __import__("xgboost").__version__, "lightgbm": __import__("lightgbm").__version__},
    }
    (C.ARTIFACTS / "metadata.json").write_text(json.dumps(meta, indent=2, default=float))
    print(summ[["model", "cv_roc_auc", "cv_roc_auc_std", "cv_pr_auc", "cv_log_loss", "n_configs"]].to_string(index=False))
    print(test_df.round(4).to_string(index=False))
    print(f"final={final_name}, threshold={thr:.3f}, AUC gain vs LR = {diff:.4f} [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
