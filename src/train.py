"""Model experiments: interpretable baseline vs three black-box models.

* 80/20 stratified train/test split (test set untouched until the end).
* All tuning uses 5-fold stratified CV on the training set only; every
  learned transformation lives inside a Pipeline, so it is refitted per fold.
* Every candidate configuration is logged to MLflow (experiments/mlflow.db)
  and exported to experiments/cv_results_<model>.csv.
* The final black-box model is chosen on mean CV ROC-AUC, refitted on the full
  training set and evaluated once on the held-out test set.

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
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score,
                             precision_recall_curve)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from . import config as C
from .data import load_modelling_table, load_raw, split

warnings.filterwarnings("ignore")
LOG_COLS = ["loan_amount", "income", "property_value"]
SCORING = {"roc_auc": "roc_auc", "average_precision": "average_precision",
           "neg_log_loss": "neg_log_loss", "f1": "f1"}
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=C.RANDOM_STATE)


def make_logreg():
    other_num = [c for c in C.NUMERIC_FEATURES if c not in LOG_COLS]
    pre = ColumnTransformer([
        ("log_money", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                                ("sc", StandardScaler())]), LOG_COLS),
        ("num", StandardScaler(), other_num),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), C.CATEGORICAL_FEATURES),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=5000, solver="lbfgs"))])


SEARCHES = {
    "logistic_regression": dict(
        kind="grid", estimator=make_logreg(),
        params={"clf__C": list(np.logspace(-3, 2, 8)), "clf__class_weight": [None, "balanced"]}),
    "random_forest": dict(
        kind="random", n_iter=12, estimator=RandomForestClassifier(n_jobs=-1, random_state=C.RANDOM_STATE),
        params={"n_estimators": [200, 300], "max_depth": [8, 12, 16, 24, None],
                "min_samples_leaf": [1, 3, 10, 30], "max_features": ["sqrt", 0.4, 0.6],
                "class_weight": [None, "balanced_subsample"]}),
    "xgboost": dict(
        kind="random", n_iter=25, estimator=XGBClassifier(tree_method="hist", n_jobs=-1, eval_metric="logloss",
                                                          random_state=C.RANDOM_STATE),
        params={"n_estimators": randint(200, 900), "learning_rate": loguniform(0.02, 0.2),
                "max_depth": randint(3, 9), "min_child_weight": randint(1, 20),
                "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.5, 0.5),
                "reg_lambda": loguniform(0.1, 20), "gamma": uniform(0, 2)}),
    "lightgbm": dict(
        kind="random", n_iter=25, estimator=LGBMClassifier(n_jobs=-1, random_state=C.RANDOM_STATE, verbose=-1),
        params={"n_estimators": randint(200, 900), "learning_rate": loguniform(0.02, 0.2),
                "num_leaves": randint(15, 128), "min_child_samples": randint(10, 200),
                "subsample": uniform(0.6, 0.4), "subsample_freq": [1], "colsample_bytree": uniform(0.5, 0.5),
                "reg_lambda": loguniform(0.1, 20)}),
}


def metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "log_loss": log_loss(y, p), "brier": brier_score_loss(y, p),
            "accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat), "f1": f1_score(y, yhat)}


def best_f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.clip(pr + rc, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(th[i])


def bootstrap_auc_diff(y, p_a, p_b, n=1000, seed=C.RANDOM_STATE):
    rng = np.random.default_rng(seed)
    y = np.asarray(y); diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        diffs.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    return float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main():
    C.EXPERIMENTS.mkdir(exist_ok=True, parents=True)
    C.ARTIFACTS.mkdir(exist_ok=True, parents=True)
    C.PROCESSED.mkdir(exist_ok=True, parents=True)

    df, log = load_modelling_table(return_log=True)
    X_tr, X_te, y_tr, y_te = split(df)
    X_tr.assign(**{C.TARGET: y_tr}).to_csv(C.PROCESSED / "train.csv", index=False)
    X_te.assign(**{C.TARGET: y_te}).to_csv(C.PROCESSED / "test.csv", index=False)
    pd.DataFrame(log, columns=["step", "rows_remaining"]).to_csv(C.EXPERIMENTS / "cleaning_log.csv", index=False)
    print(f"train {X_tr.shape}, test {X_te.shape}, denial rate train {y_tr.mean():.3f} test {y_te.mean():.3f}")

    mlflow.set_tracking_uri(f"sqlite:///{C.EXPERIMENTS / 'mlflow.db'}")
    mlflow.set_experiment("hmda_denial_prediction")

    summary, fitted = [], {}
    for name, spec in SEARCHES.items():
        t0 = time.time()
        if spec["kind"] == "grid":
            search = GridSearchCV(spec["estimator"], spec["params"], scoring=SCORING, refit="roc_auc",
                                  cv=CV, n_jobs=1 if name != "logistic_regression" else 4)
        else:
            search = RandomizedSearchCV(spec["estimator"], spec["params"], n_iter=spec["n_iter"],
                                        scoring=SCORING, refit="roc_auc", cv=CV, n_jobs=1,
                                        random_state=C.RANDOM_STATE)
        search.fit(X_tr, y_tr)
        elapsed = time.time() - t0
        res = pd.DataFrame(search.cv_results_)
        keep = ["params"] + [c for c in res.columns if c.startswith(("mean_test_", "std_test_", "rank_test_roc"))] + ["mean_fit_time"]
        res[keep].sort_values("rank_test_roc_auc").to_csv(C.EXPERIMENTS / f"cv_results_{name}.csv", index=False)

        with mlflow.start_run(run_name=f"{name}_search"):
            mlflow.set_tags({"model_family": name, "search": spec["kind"], "cv": "5-fold stratified"})
            for i, row in res.iterrows():
                with mlflow.start_run(run_name=f"{name}_cand{i:02d}", nested=True):
                    mlflow.log_params({k: (str(v) if v is None else v) for k, v in row["params"].items()})
                    mlflow.log_metrics({f"cv_{m}": row[f"mean_test_{m}"] for m in SCORING})
                    mlflow.log_metrics({f"cv_{m}_std": row[f"std_test_{m}"] for m in SCORING})
            mlflow.log_params({f"best_{k}": v for k, v in search.best_params_.items()})
            b = search.best_index_
            mlflow.log_metrics({f"best_cv_{m}": res.loc[b, f"mean_test_{m}"] for m in SCORING})
            mlflow.log_metric("search_seconds", elapsed)

        summary.append({"model": name, "cv_roc_auc": res.loc[b, "mean_test_roc_auc"],
                        "cv_roc_auc_std": res.loc[b, "std_test_roc_auc"],
                        "cv_pr_auc": res.loc[b, "mean_test_average_precision"],
                        "cv_log_loss": -res.loc[b, "mean_test_neg_log_loss"],
                        "cv_f1@0.5": res.loc[b, "mean_test_f1"],
                        "n_configs": len(res), "search_minutes": elapsed / 60,
                        "best_params": json.dumps({k: (v if not isinstance(v, (np.floating, np.integer)) else v.item())
                                                   for k, v in search.best_params_.items()}, default=str)})
        fitted[name] = search.best_estimator_
        print(f"{name:20s} CV AUC {summary[-1]['cv_roc_auc']:.4f} ± {summary[-1]['cv_roc_auc_std']:.4f}  ({elapsed/60:.1f} min)")

    summ = pd.DataFrame(summary)
    summ.to_csv(C.EXPERIMENTS / "model_comparison_cv.csv", index=False)

    black_box = summ[summ.model != "logistic_regression"].sort_values("cv_roc_auc", ascending=False)
    final_name = black_box.iloc[0]["model"]
    final = fitted[final_name]
    baseline = fitted["logistic_regression"]

    # Decision threshold chosen on out-of-fold training predictions (never on test)
    oof = cross_val_predict(final, X_tr, y_tr, cv=CV, method="predict_proba")[:, 1]
    thr = best_f1_threshold(y_tr, oof)

    test_rows = []
    probs = {}
    for name, est in fitted.items():
        p = est.predict_proba(X_te)[:, 1]
        probs[name] = p
        test_rows.append({"model": name, "threshold": 0.5, **metrics(y_te, p, 0.5)})
        test_rows.append({"model": name, "threshold": "F1-opt (OOF)", **metrics(y_te, p, thr if name == final_name else
                          best_f1_threshold(y_tr, cross_val_predict(est, X_tr, y_tr, cv=CV, method="predict_proba")[:, 1]))})
    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(C.EXPERIMENTS / "test_metrics.csv", index=False)

    diff, lo, hi = bootstrap_auc_diff(y_te.to_numpy(), probs[final_name], probs["logistic_regression"])

    with mlflow.start_run(run_name=f"FINAL_{final_name}"):
        mlflow.set_tags({"stage": "final", "model_family": final_name})
        mlflow.log_params({k: v for k, v in final.get_params().items()
                           if k in SEARCHES[final_name]["params"]})
        mlflow.log_param("decision_threshold", thr)
        for r in test_rows:
            if r["model"] == final_name:
                tag = "05" if r["threshold"] == 0.5 else "opt"
                mlflow.log_metrics({f"test_{k}_{tag}": v for k, v in r.items() if k not in ("model", "threshold")})
        mlflow.log_metrics({"test_auc_gain_vs_logreg": diff, "test_auc_gain_ci_low": lo, "test_auc_gain_ci_high": hi})

    joblib.dump(final, C.ARTIFACTS / "model.joblib")
    joblib.dump(baseline, C.ARTIFACTS / "baseline_logreg.joblib")
    meta = {
        "final_model": final_name,
        "features": C.FEATURES, "numeric_features": C.NUMERIC_FEATURES,
        "categorical_features": C.CATEGORICAL_FEATURES,
        "target": "P(denied)", "class_names": C.CLASS_NAMES,
        "decision_threshold_f1_oof": thr,
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)), "denial_rate_train": float(y_tr.mean()),
        "test_auc_gain_vs_logreg": {"mean": diff, "ci95": [lo, hi]},
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "xgboost": __import__("xgboost").__version__, "lightgbm": __import__("lightgbm").__version__},
    }
    (C.ARTIFACTS / "metadata.json").write_text(json.dumps(meta, indent=2, default=float))
    print(summ[["model", "cv_roc_auc", "cv_roc_auc_std", "cv_pr_auc", "cv_log_loss"]].to_string(index=False))
    print(test_df.to_string(index=False))
    print(f"final={final_name}, threshold={thr:.3f}, AUC gain vs LR = {diff:.4f} [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
