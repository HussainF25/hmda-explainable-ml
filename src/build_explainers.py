"""Build and save the SHAP and LIME explainer artifacts for the final model.

Run after src.train:  python -m src.build_explainers
"""
import joblib
import pandas as pd

from . import config as C
from .explain import build_explainer_artifacts

if __name__ == "__main__":
    model = joblib.load(C.ARTIFACTS / "model.joblib")
    X_train = pd.read_csv(C.PROCESSED / "train.csv")[C.FEATURES]
    build_explainer_artifacts(model, X_train)
    # A few held-out rows the app can load as ready-made examples
    test = pd.read_csv(C.PROCESSED / "test.csv")
    test.sample(100, random_state=7).to_csv(C.ARTIFACTS / "example_inputs.csv", index=False)
    print("saved:", sorted(p.name for p in C.ARTIFACTS.iterdir()))
