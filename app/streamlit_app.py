"""Explainable mortgage-denial predictor (HMDA 2024, Oregon).

The app only LOADS saved artifacts (model + SHAP/LIME explainers); it never
retrains anything when a user asks for a prediction.

Run locally:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src.explain import ExplanationEngine  # noqa: E402

st.set_page_config(page_title="Explainable mortgage decision model", page_icon="🏠", layout="wide")
BLUE, ORANGE = "#2b6cb0", "#dd6b20"


@st.cache_resource(show_spinner="Loading saved model and explainers…")
def load_engine() -> ExplanationEngine:
    return ExplanationEngine(C.ARTIFACTS)


@st.cache_data
def load_examples() -> pd.DataFrame:
    return pd.read_csv(C.ARTIFACTS / "example_inputs.csv")


@st.cache_data(show_spinner=False)
def run_explanation(row_tuple: tuple, seed: int, num_samples: int):
    x = pd.DataFrame([dict(zip(C.FEATURES, row_tuple))])
    for c in C.CATEGORICAL_FEATURES:
        x[c] = x[c].astype(int)
    return load_engine().explain(x, seed=seed, num_samples=num_samples)


engine = load_engine()
meta = engine.meta
examples = load_examples()
THRESH = float(meta["decision_threshold_f1_oof"])

DEFAULTS = {
    "loan_amount": 300_000.0, "income": 120.0, "property_value": 450_000.0, "loan_to_value_ratio": 66.7,
    "debt_to_income_ratio": 38.0, "loan_term": 360.0, "applicant_age": 40.0,
    "tract_to_msa_income_percentage": 100.0, "ffiec_msa_md_median_family_income": 116_900.0,
    "tract_median_age_of_housing_units": 40.0,
    "loan_type": 1, "loan_purpose": 1, "lien_status": 1, "occupancy_type": 1, "construction_method": 1,
    "open_end_line_of_credit": 2, "business_or_commercial_purpose": 2, "interest_only_payment": 2,
    "balloon_payment": 2, "submission_of_application": 1, "conforming_loan_limit": 1, "total_units": 1,
    "has_coapplicant": 0,
}
DTI_CHOICES = [15.0, 25.0, 33.0] + [float(v) for v in range(36, 50)] + [55.0, 65.0]
DTI_LABEL = {15.0: "< 20%", 25.0: "20% – <30%", 33.0: "30% – <36%", 55.0: "50% – 60%", 65.0: "> 60%"}
AGE_CHOICES = {22.0: "Under 25", 30.0: "25–34", 40.0: "35–44", 50.0: "45–54", 60.0: "55–64",
               70.0: "65–74", 78.0: "75+"}
METRO_INCOMES = sorted({float(v) for v in examples["ffiec_msa_md_median_family_income"]} | {116_900.0})

if "inputs" not in st.session_state:
    st.session_state.inputs = DEFAULTS.copy()


def clear_widget_state():
    """Forget widget values so the form re-initialises from st.session_state.inputs."""
    for k in [k for k in st.session_state.keys() if str(k).startswith("in_")]:
        del st.session_state[k]

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("About this model")
    st.write(
        f"A **{meta['final_model'].replace('_', ' ').title()}** model trained on {meta['n_train']:,} Oregon "
        "mortgage applications reported under the Home Mortgage Disclosure Act (2024). "
        "It estimates the probability that an application is **denied**.")
    st.write("Both explanations below explain the same number: the model's predicted "
             "**probability of denial** (probability scale, 0–1).")
    st.caption("Race, ethnicity, sex and neighbourhood minority share are deliberately not model inputs. "
               "Educational project, not financial advice.")
    st.divider()
    st.subheader("Explanation settings")
    lime_seed = st.number_input("LIME random seed", 0, 10_000, C.RANDOM_STATE, step=1)
    lime_samples = st.select_slider("LIME perturbation samples", [1000, 2000, 5000, 10000], value=5000)
    st.divider()
    if st.button("🎲 Load a random held-out applicant"):
        clear_widget_state()
        r = examples.sample(1).iloc[0]
        st.session_state.inputs = {f: (int(r[f]) if f in C.CATEGORICAL_FEATURES else float(r[f]))
                                   for f in C.FEATURES}
        st.session_state.example_truth = "Denied" if int(r[C.TARGET]) == 1 else "Approved"
        st.session_state.loaded_example = dict(st.session_state.inputs)
        st.session_state.run = True
    if st.button("↺ Reset to defaults"):
        clear_widget_state()
        st.session_state.inputs = DEFAULTS.copy()
        st.session_state.pop("example_truth", None)
        st.session_state.pop("loaded_example", None)

st.title("🏠 Why would this mortgage application be denied?")
st.write("Enter one application. The app predicts the chance of denial and explains the prediction "
         "with **SHAP** and **LIME**, then checks whether the two explanations agree.")

inp = st.session_state.inputs


def cat_select(col, feature, container):
    labels = C.CATEGORY_LABELS[feature]
    codes = [c for c in engine.levels[feature]]
    return container.selectbox(C.FEATURE_LABELS[feature], codes, index=codes.index(inp[feature]),
                               format_func=lambda v: labels.get(v, str(v)), key=f"in_{feature}")


def num_input(feature, container, step=1.0, fmt="%.0f"):
    lo, hi = C.NUMERIC_RANGES[feature]
    val = float(np.clip(inp[feature], lo, hi))
    return container.number_input(C.FEATURE_LABELS[feature], min_value=float(lo), max_value=float(hi),
                                  value=val, step=step, format=fmt, key=f"in_{feature}")


# ---------------------------------------------------------------- input form
with st.form("application"):
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown("**Loan**")
    v = {}
    v["loan_amount"] = num_input("loan_amount", c1, 5_000.0)
    v["loan_term"] = num_input("loan_term", c1, 12.0)
    for f in ["loan_type", "loan_purpose", "lien_status", "open_end_line_of_credit",
              "interest_only_payment", "balloon_payment", "conforming_loan_limit"]:
        v[f] = cat_select(None, f, c1 if f in ("loan_type", "loan_purpose", "lien_status") else c2)
    c2.markdown("**Property**")
    v["property_value"] = num_input("property_value", c2, 5_000.0)
    v["loan_to_value_ratio"] = num_input("loan_to_value_ratio", c2, 0.5, "%.1f")
    for f in ["occupancy_type", "construction_method", "total_units"]:
        v[f] = cat_select(None, f, c2)
    c3.markdown("**Applicant**")
    v["income"] = num_input("income", c3, 1.0)
    v["debt_to_income_ratio"] = c3.selectbox(
        C.FEATURE_LABELS["debt_to_income_ratio"], DTI_CHOICES,
        index=DTI_CHOICES.index(min(DTI_CHOICES, key=lambda d: abs(d - inp["debt_to_income_ratio"]))),
        format_func=lambda d: DTI_LABEL.get(d, f"{d:.0f}%"), help="HMDA reports DTI in bands; 36–49% exactly.",
        key="in_debt_to_income_ratio")
    v["applicant_age"] = c3.selectbox(
        C.FEATURE_LABELS["applicant_age"], list(AGE_CHOICES),
        index=list(AGE_CHOICES).index(min(AGE_CHOICES, key=lambda a: abs(a - inp["applicant_age"]))),
        format_func=AGE_CHOICES.get, key="in_applicant_age")
    for f in ["has_coapplicant", "submission_of_application", "business_or_commercial_purpose"]:
        v[f] = cat_select(None, f, c3)
    c4.markdown("**Neighbourhood**")
    v["tract_to_msa_income_percentage"] = num_input("tract_to_msa_income_percentage", c4, 1.0)
    v["ffiec_msa_md_median_family_income"] = c4.selectbox(
        C.FEATURE_LABELS["ffiec_msa_md_median_family_income"], METRO_INCOMES,
        index=METRO_INCOMES.index(min(METRO_INCOMES, key=lambda m: abs(m - inp["ffiec_msa_md_median_family_income"]))),
        format_func=lambda m: f"${m:,.0f}", help="One value per Oregon metro area (FFIEC estimate).",
        key="in_ffiec_msa_md_median_family_income")
    v["tract_median_age_of_housing_units"] = num_input("tract_median_age_of_housing_units", c4, 1.0)
    submitted = st.form_submit_button("Predict and explain", type="primary")


# ---------------------------------------------------------------- validation
def validate(v):
    errors, warnings = [], []
    for f, (lo, hi) in C.NUMERIC_RANGES.items():
        if not (lo <= v[f] <= hi):
            errors.append(f"{C.FEATURE_LABELS[f]} must be between {lo:,} and {hi:,}.")
    if v["loan_amount"] > v["property_value"] * 1.5:
        errors.append("Loan amount is more than 150% of the property value.")
    implied = 100 * v["loan_amount"] / v["property_value"]
    if v["lien_status"] == 1 and abs(implied - v["loan_to_value_ratio"]) > 15:
        warnings.append(f"For a first lien, loan ÷ value is {implied:.1f}% but combined LTV is "
                        f"{v['loan_to_value_ratio']:.1f}%. Check the inputs.")
    if v["lien_status"] == 2 and v["loan_to_value_ratio"] < implied - 1:
        errors.append("For a subordinate lien, combined LTV cannot be below this loan's own loan-to-value.")
    if v["loan_amount"] / (v["income"] * 1000) > 15:
        warnings.append("Loan is more than 15× annual income, which is far outside typical training data.")
    return errors, warnings


if submitted:
    new_inputs = {f: v[f] for f in C.FEATURES}
    loaded = st.session_state.get("loaded_example")
    if loaded is None or any(abs(float(new_inputs[f]) - float(loaded[f])) > 1e-9 for f in C.FEATURES):
        st.session_state.pop("example_truth", None)  # user edited the example: actual outcome no longer applies
    st.session_state.inputs = new_inputs
    st.session_state.run = True

if "example_truth" in st.session_state:
    st.info(f"Loaded a real held-out application. Its actual outcome was **{st.session_state.example_truth}**.")

if not st.session_state.get("run"):
    st.stop()

v = {f: st.session_state.inputs[f] for f in C.FEATURES}
errors, warns = validate(v)
for w in warns:
    st.warning(w)
if errors:
    for e in errors:
        st.error(e)
    st.stop()

row = tuple(float(v[f]) for f in C.FEATURES)
with st.spinner("Computing prediction, SHAP and LIME…"):
    e = run_explanation(row, int(lime_seed), int(lime_samples))

# ---------------------------------------------------------------- prediction
st.divider()
p = e.p_denied
label = "Denied" if p >= THRESH else "Approved"
m1, m2, m3, m4 = st.columns(4)
m1.metric("Predicted outcome", label)
m2.metric("P(denied)", f"{p:.1%}")
m3.metric("P(approved)", f"{1 - p:.1%}")
m4.metric("Decision threshold", f"{THRESH:.2f}", help="Chosen to maximise F1 on out-of-fold training "
          "predictions (denials are the minority class). At 0.5 the label would be "
          f"{'Denied' if p >= 0.5 else 'Approved'}.")
st.progress(min(max(p, 0.0), 1.0), text=f"Denial probability {p:.1%} (training-set average {meta['denial_rate_train']:.1%})")

t = e.table()


def bar(ax, vals, title, xlabel, rules=None):
    vals = vals.reindex(vals.abs().sort_values().index)[-10:]
    names = [C.FEATURE_LABELS[f] if rules is None else rules.get(f, f).replace(f, C.FEATURE_LABELS[f])
             for f in vals.index]
    ax.barh(names, vals, color=[ORANGE if x > 0 else BLUE for x in vals])
    ax.axvline(0, color="k", lw=.7); ax.set_title(title); ax.set_xlabel(xlabel)
    for y, x in enumerate(vals):
        ax.text(x, y, f" {x:+.3f} ", va="center", ha="left" if x >= 0 else "right", fontsize=8)
    ax.margins(x=0.25)


tab1, tab2, tab3, tab4 = st.tabs(["Explanations", "Diagnostics", "Agreement", "Plain-language summary"])
with tab1:
    a, b = st.columns(2)
    with a:
        st.subheader("SHAP")
        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        bar(ax, e.shap_values, "SHAP: contribution to P(denied)", "Change in probability vs baseline")
        st.pyplot(fig); plt.close(fig)
        st.caption("Orange pushes towards denial; blue pushes towards approval. Values add up exactly: "
                   f"baseline {e.shap_base:.3f} + sum of contributions = {e.shap_recon:.3f}.")
    with b:
        st.subheader("LIME")
        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        bar(ax, e.lime_weights, "LIME: local surrogate weights for P(denied)", "Weight (probability scale)",
            rules=e.lime_rules)
        st.pyplot(fig); plt.close(fig)
        st.caption("LIME perturbs the applicant thousands of times, fits a weighted linear model to the "
                   "black-box output nearby, and reports the weight of each condition the applicant meets.")

with tab2:
    a, b = st.columns(2)
    with a:
        st.subheader("LIME diagnostics")
        st.table(pd.DataFrame({
            "value": [f"{e.lime_r2:.3f}", f"{p:.4f}", f"{e.lime_local_pred:.4f}",
                      f"{abs(e.lime_local_pred - p):.4f}", f"{e.lime_intercept:.4f}"]},
            index=["Local weighted fidelity (R²)", "Black-box prediction P(denied)",
                   "Surrogate prediction at this point", "|black-box − surrogate|", "Surrogate intercept"]))
        if e.lime_r2 < 0.3:
            st.warning("Low fidelity: the linear surrogate fits the model poorly around this applicant. "
                       "Treat the LIME weights with caution.")
    with b:
        st.subheader("SHAP diagnostics")
        st.table(pd.DataFrame({"value": [f"{e.shap_base:.4f}", f"{e.shap_values.sum():+.4f}",
                                         f"{e.shap_recon:.4f}", f"{p:.4f}", f"{e.shap_abs_error:.2e}",
                                         "Probability of denial (0–1)"]},
                              index=["Baseline E[f(x)] (expected value)", "Sum of SHAP values",
                                     "Reconstructed output", "Model output P(denied)",
                                     "Absolute reconstruction error", "Output scale"]))
    st.subheader("Per-feature values")
    show = t.copy()
    show.insert(0, "input", [f"{v[f]:,.1f}" if f not in C.CATEGORY_LABELS
                             else str(C.CATEGORY_LABELS[f].get(int(v[f]), v[f])) for f in show.index])
    show.index = [C.FEATURE_LABELS[f] for f in show.index]
    st.dataframe(show.rename(columns={"shap": "SHAP value", "lime": "LIME weight"}), width="stretch")

with tab3:
    st.subheader("Do SHAP and LIME tell the same story?")
    c1, c2 = st.columns(2)
    c1.metric("Top-3 feature agreement", f"{e.top3_agreement:.2f}", help="|top-3 SHAP ∩ top-3 LIME| / 3, "
              "ranking features by absolute importance.")
    c2.metric("Directional agreement (shared features)",
              "n/a" if np.isnan(e.directional_agreement) else f"{e.directional_agreement:.2f}",
              help="Share of the shared top-3 features where SHAP and LIME have the same sign.")
    st.table(pd.DataFrame({"SHAP top-3": [C.FEATURE_LABELS[f] for f in e.top3_shap],
                           "LIME top-3": [C.FEATURE_LABELS[f] for f in e.top3_lime]}, index=[1, 2, 3]))
    if e.shared:
        st.write("Shared features: " + ", ".join(
            f"**{C.FEATURE_LABELS[f]}** (SHAP {e.shap_values[f]:+.3f}, LIME {e.lime_weights[f]:+.3f})"
            for f in e.shared))
    st.caption("Both methods explain the same output, P(denied), and both are expressed over the same 23 "
               "original input features, so the rankings are directly comparable.")

with tab4:
    st.subheader("What this means")
    up = e.shap_values[e.shap_values > 0].sort_values(ascending=False).head(3)
    down = e.shap_values[e.shap_values < 0].sort_values().head(3)

    def describe(f):
        val = v[f]
        if f in C.CATEGORY_LABELS:
            return f"{C.FEATURE_LABELS[f].lower()} = {C.CATEGORY_LABELS[f].get(int(val), val)}"
        return f"{C.FEATURE_LABELS[f].lower()} of {val:,.0f}"

    level = "high" if p >= 0.5 else "elevated" if p >= THRESH else "low"
    st.markdown(
        f"The model estimates a **{p:.0%} chance this application would be denied**, which is {level} compared "
        f"with the typical application ({meta['denial_rate_train']:.0%}).")
    if len(up):
        st.markdown("**Factors that raised the estimated risk most:** " +
                    "; ".join(f"{describe(f)} (+{s * 100:.1f} points)" for f, s in up.items()) + ".")
    if len(down):
        st.markdown("**Factors that lowered it most:** " +
                    "; ".join(f"{describe(f)} ({s * 100:.1f} points)" for f, s in down.items()) + ".")
    agree_txt = ("The two explanation methods largely agree on what matters here"
                 if e.top3_agreement >= 2 / 3 else
                 "The two explanation methods only partly agree here, so read the factors as indicative")
    st.markdown(f"{agree_txt} (top-3 agreement {e.top3_agreement:.2f}, LIME fit R² {e.lime_r2:.2f}).")
    st.markdown("""
**Limitations to keep in mind**
- These explanations describe **what the model learned from past data**, not the lender's actual reasons and not what *causes* a denial. Changing one input will not necessarily change a real decision.
- Important information lenders use, especially **credit score and credit history**, is not in the public data, so the model cannot see it. Its estimate can be far off for an individual.
- SHAP values depend on the reference (baseline) group of past applicants; LIME depends on random sampling and on how values are grouped into ranges, so its weights can change between runs (see the seed setting in the sidebar).
- When features are related (for example loan amount and lien type), both methods may split credit between them in ways that are hard to interpret.
- The model is trained on Oregon applications from 2024 and may not apply elsewhere or in other years.
""")
