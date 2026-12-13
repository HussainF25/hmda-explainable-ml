"""Sensitivity check: how do LIME's discretisation choices affect fidelity and agreement?

Re-explains the same 50 evaluation observations with three LIME configurations
(the app uses the first). SHAP is unchanged. Output: experiments/lime_ablation.csv

Run:  python -m src.lime_ablation
"""
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from sklearn.utils import check_random_state

from . import config as C
from .explain import ExplanationEngine, agreement, to_lime_space

CONFIGS = {
    "quartile (deployed)": dict(discretize_continuous=True, discretizer="quartile"),
    "decile": dict(discretize_continuous=True, discretizer="decile"),
    "no discretisation (continuous)": dict(discretize_continuous=False),
}

if __name__ == "__main__":
    eng = ExplanationEngine()
    train = pd.read_csv(C.PROCESSED / "train.csv")
    test = pd.read_csv(C.PROCESSED / "test.csv")
    ev = pd.read_csv(C.EXPERIMENTS / "explanations_eval_50.csv")
    rng = np.random.default_rng(C.RANDOM_STATE)
    lime_train = to_lime_space(train.iloc[rng.choice(len(train), 5000, replace=False)], eng.levels)
    base = eng.lime
    rows = []
    for name, kw in CONFIGS.items():
        lx = LimeTabularExplainer(lime_train, mode="classification", feature_names=C.FEATURES,
                                  class_names=C.CLASS_NAMES, categorical_features=[C.FEATURES.index(c) for c in C.CATEGORICAL_FEATURES],
                                  categorical_names={i: base.categorical_names[i] for i in [C.FEATURES.index(c) for c in C.CATEGORICAL_FEATURES]}, random_state=C.RANDOM_STATE, **kw)
        for idx in ev.test_index:
            x = test.loc[[idx], C.FEATURES]
            e = eng.explain(x)  # SHAP values (unchanged)
            rs = check_random_state(C.RANDOM_STATE)  # same per-explanation seeding as the app
            lx.random_state = rs; lx.base.random_state = rs
            if getattr(lx, "discretizer", None) is not None:
                lx.discretizer.random_state = rs
            exp = lx.explain_instance(to_lime_space(x, eng.levels)[0], eng._lime_predict_fn, labels=(1,),
                                      num_features=len(C.FEATURES), num_samples=5000)
            w = dict(exp.as_map()[1])
            lw = pd.Series({f: w.get(i, 0.0) for i, f in enumerate(C.FEATURES)})
            _, top_l, shared, frac, direc = agreement(e.shap_values, lw)
            rows.append({"config": name, "test_index": idx, "lime_r2": exp.score, "top3_agreement": frac,
                         "directional_agreement": direc, "dti_in_lime_top3": "debt_to_income_ratio" in top_l})
        print(name, "done")
    df = pd.DataFrame(rows)
    out = df.groupby("config", sort=False).agg(
        lime_r2_mean=("lime_r2", "mean"), lime_r2_median=("lime_r2", "median"),
        top3_agreement_mean=("top3_agreement", "mean"), directional_mean=("directional_agreement", "mean"),
        dti_in_lime_top3=("dti_in_lime_top3", "sum"))
    out.to_csv(C.EXPERIMENTS / "lime_ablation.csv")
    print(out.round(3))
