"""Shared explanation engine used by the evaluation script AND the Streamlit app.

Both LIME and SHAP explain exactly the same quantity: the black-box model's
predicted probability of denial, P(denied | x), on the probability scale, and
both attribute it to the same 23 original input features (categoricals are
kept as single columns, so no one-hot mapping is needed).

* SHAP: TreeExplainer, interventional perturbation against a fixed background
  sample of training rows, model_output="probability".
  base_value + sum(shap_values) reconstructs P(denied).
* LIME: LimeTabularExplainer with quartile discretisation of numeric features
  and categorical features sampled from training frequencies. It fits a
  weighted ridge surrogate to P(denied); its weighted R^2 (exp.score) is the
  local fidelity.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.utils import check_random_state

from . import config as C

N_BACKGROUND = 200
N_LIME_TRAIN = 5000
LIME_SAMPLES = 5000
TOP_K = 3


# --------------------------------------------------------------------------- encoding for LIME
def category_levels(X: pd.DataFrame) -> dict:
    """Sorted list of HMDA codes per categorical feature (LIME needs 0..k-1 indices)."""
    return {c: sorted(int(v) for v in X[c].unique()) for c in C.CATEGORICAL_FEATURES}


def to_lime_space(X: pd.DataFrame, levels: dict) -> np.ndarray:
    Z = X[C.FEATURES].copy().astype(float)
    for c in C.CATEGORICAL_FEATURES:
        idx = {v: i for i, v in enumerate(levels[c])}
        Z[c] = X[c].map(idx).astype(float)
    return Z.to_numpy()


def from_lime_space(Z: np.ndarray, levels: dict) -> pd.DataFrame:
    df = pd.DataFrame(Z, columns=C.FEATURES)
    for c in C.CATEGORICAL_FEATURES:
        codes = np.asarray(levels[c])
        df[c] = codes[np.clip(np.rint(df[c]).astype(int), 0, len(codes) - 1)]
    return df


# --------------------------------------------------------------------------- artifact building
def build_explainer_artifacts(model, X_train: pd.DataFrame, out_dir=C.ARTIFACTS, seed=C.RANDOM_STATE):
    """Fit-free construction of SHAP/LIME explainers from the training data; saved to disk."""
    rng = np.random.default_rng(seed)
    levels = category_levels(X_train)
    bg = X_train.iloc[rng.choice(len(X_train), N_BACKGROUND, replace=False)][C.FEATURES]
    lime_rows = X_train.iloc[rng.choice(len(X_train), N_LIME_TRAIN, replace=False)]

    out_dir.mkdir(parents=True, exist_ok=True)
    # The explainers are saved as their defining data + settings, not as pickles: a pickled
    # LIME explainer stores Python lambdas by value and breaks across Python versions
    # (observed: built on 3.13, failed on 3.14). Rebuilding from these files is
    # deterministic and involves no model training.
    bg.to_csv(out_dir / "shap_background.csv", index=False)
    lime_rows[C.FEATURES].to_csv(out_dir / "lime_training_sample.csv", index=False)
    (out_dir / "category_levels.json").write_text(json.dumps(levels))
    (out_dir / "explainer_config.json").write_text(json.dumps({
        "shap": {"explainer": "TreeExplainer", "feature_perturbation": "interventional",
                 "model_output": "probability", "n_background": N_BACKGROUND},
        "lime": {"discretize_continuous": True, "discretizer": "quartile", "random_state": seed,
                 "n_training_rows": N_LIME_TRAIN, "num_samples": LIME_SAMPLES},
    }, indent=2))


def make_shap_explainer(model, background: pd.DataFrame):
    masker = shap.maskers.Independent(background[C.FEATURES], max_samples=len(background))
    return shap.TreeExplainer(model, data=masker, feature_perturbation="interventional",
                              model_output="probability")


def make_lime_explainer(lime_rows: pd.DataFrame, levels: dict, seed=C.RANDOM_STATE):
    cat_idx = [C.FEATURES.index(c) for c in C.CATEGORICAL_FEATURES]
    cat_names = {C.FEATURES.index(c): [C.CATEGORY_LABELS[c].get(v, str(v)) for v in levels[c]]
                 for c in C.CATEGORICAL_FEATURES}
    return LimeTabularExplainer(
        training_data=to_lime_space(lime_rows, levels), mode="classification",
        feature_names=C.FEATURES, class_names=C.CLASS_NAMES,
        categorical_features=cat_idx, categorical_names=cat_names,
        discretize_continuous=True, discretizer="quartile", random_state=seed)


# --------------------------------------------------------------------------- explanation result
@dataclass
class Explanation:
    p_denied: float
    shap_values: pd.Series          # per original feature, probability scale
    shap_base: float
    shap_recon: float
    shap_abs_error: float
    lime_weights: pd.Series         # per original feature (weight of the rule the instance satisfies)
    lime_rules: dict                # feature -> human-readable rule, e.g. "income <= 80.00"
    lime_r2: float
    lime_local_pred: float
    lime_intercept: float
    top3_shap: list = field(default_factory=list)
    top3_lime: list = field(default_factory=list)
    top3_agreement: float = np.nan
    shared: list = field(default_factory=list)
    directional_agreement: float = np.nan

    def table(self) -> pd.DataFrame:
        df = pd.DataFrame({"shap": self.shap_values, "lime": self.lime_weights})
        df["shap_rank"] = df.shap.abs().rank(ascending=False).astype(int)
        df["lime_rank"] = df.lime.abs().rank(ascending=False).astype(int)
        df["lime_rule"] = pd.Series(self.lime_rules)
        return df.sort_values("shap_rank")


def agreement(shap_vals: pd.Series, lime_w: pd.Series, k=TOP_K):
    top_s = list(shap_vals.abs().sort_values(ascending=False).index[:k])
    top_l = list(lime_w.abs().sort_values(ascending=False).index[:k])
    shared = [f for f in top_s if f in top_l]
    frac = len(shared) / k
    if shared:
        same = [np.sign(shap_vals[f]) == np.sign(lime_w[f]) for f in shared]
        direc = float(np.mean(same))
    else:
        direc = np.nan
    return top_s, top_l, shared, frac, direc


class ExplanationEngine:
    """Loads saved artifacts once; explains single observations without retraining."""

    def __init__(self, artifact_dir=C.ARTIFACTS):
        self.model = joblib.load(artifact_dir / "model.joblib")
        self.levels = json.loads((artifact_dir / "category_levels.json").read_text())
        self.shap = make_shap_explainer(self.model, pd.read_csv(artifact_dir / "shap_background.csv"))
        self.lime = make_lime_explainer(pd.read_csv(artifact_dir / "lime_training_sample.csv"), self.levels)
        self.meta = json.loads((artifact_dir / "metadata.json").read_text())

    # ---- black-box output being explained: P(denied)
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[C.FEATURES])[:, 1]

    def _lime_predict_fn(self, Z: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(from_lime_space(Z, self.levels))

    def _set_lime_seed(self, seed: int):
        # Reset every random state LIME uses (explainer, ridge base, and the discretiser that
        # samples values inside quartile bins), so an explanation depends only on (x, seed) and
        # not on how many explanations were computed before it in the same process.
        rs = check_random_state(seed)
        self.lime.random_state = rs
        self.lime.base.random_state = rs
        if getattr(self.lime, "discretizer", None) is not None:
            self.lime.discretizer.random_state = rs

    def explain(self, x: pd.DataFrame, seed: int = C.RANDOM_STATE, num_samples: int = LIME_SAMPLES) -> Explanation:
        x = x[C.FEATURES].iloc[[0]].copy()
        p = float(self.predict(x)[0])

        sv = self.shap.shap_values(x)
        sv = np.asarray(sv)
        if sv.ndim == 3:            # (n, features, classes) in some shap versions
            sv = sv[..., 1]
        sv = sv.reshape(-1)
        base = self.shap.expected_value
        base = float(np.atleast_1d(base)[-1])
        shap_s = pd.Series(sv, index=C.FEATURES)
        recon = base + float(sv.sum())

        self._set_lime_seed(seed)
        z = to_lime_space(x, self.levels)[0]
        exp = self.lime.explain_instance(z, self._lime_predict_fn, labels=(1,),
                                         num_features=len(C.FEATURES), num_samples=num_samples)
        weights = dict(exp.as_map()[1])
        lime_s = pd.Series({f: weights.get(i, 0.0) for i, f in enumerate(C.FEATURES)})
        rules = {}
        for (rule, _w), (i, _w2) in zip(exp.as_list(label=1), exp.as_map()[1]):
            rules[C.FEATURES[i]] = rule
        top_s, top_l, shared, frac, direc = agreement(shap_s, lime_s)
        return Explanation(
            p_denied=p, shap_values=shap_s, shap_base=base, shap_recon=recon,
            shap_abs_error=abs(recon - p), lime_weights=lime_s, lime_rules=rules,
            lime_r2=float(exp.score), lime_local_pred=float(np.atleast_1d(exp.local_pred)[0]),
            lime_intercept=float(exp.intercept[1]),
            top3_shap=top_s, top3_lime=top_l, top3_agreement=frac, shared=shared,
            directional_agreement=direc)
