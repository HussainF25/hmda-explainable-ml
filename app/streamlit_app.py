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
import re
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src.explain import ExplanationEngine  # noqa: E402

st.set_page_config(page_title="Manzoor Hai?", page_icon="🏠", layout="wide")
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
LIME_SEED, LIME_SAMPLES = C.RANDOM_STATE, 5000  # fixed so the same application always gets the same explanation

DEFAULTS = {
    "loan_amount": 305_000.0, "income": 120.0, "property_value": 455_000.0, "loan_to_value_ratio": 67.0,
    "debt_to_income_ratio": 38.0, "loan_term": 360.0, "applicant_age": 40.0,
    "tract_to_msa_income_percentage": 100.0, "ffiec_msa_md_median_family_income": 116_900.0,
    "tract_median_age_of_housing_units": 40.0,
    "loan_type": 1, "loan_purpose": 1, "lien_status": 1, "occupancy_type": 1, "construction_method": 1,
    "open_end_line_of_credit": 2, "business_or_commercial_purpose": 2, "interest_only_payment": 2,
    "balloon_payment": 2, "submission_of_application": 1, "conforming_loan_limit": 1, "total_units": 1,
    "has_coapplicant": 0,
}

# ---------------------------------------------------------------- dropdown ranges
# HMDA publishes money amounts as $10k midpoints, so these steps match the training data.
MONEY = [float(v) for v in range(5_000, 1_000_000, 10_000)]
OPTIONS = {
    "loan_amount": MONEY + [float(v) for v in range(1_005_000, 3_000_000, 100_000)],
    "property_value": MONEY[1:] + [float(v) for v in range(1_005_000, 5_000_000, 100_000)],
    "income": [float(v) for v in [*range(5, 10), *range(10, 100, 5), *range(100, 200, 10),
                                  *range(200, 500, 25), 500, 600, 800, 1000, 1500, 2000]],
    "debt_to_income_ratio": [15.0, 25.0, 33.0] + [float(v) for v in range(36, 50)] + [55.0, 65.0],
    "applicant_age": [22.0, 30.0, 40.0, 50.0, 60.0, 70.0, 78.0],
    "loan_term": [60.0, 120.0, 180.0, 240.0, 300.0, 360.0, 480.0],
    "tract_to_msa_income_percentage": [50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 135.0,
                                       150.0, 175.0, 200.0],
    "ffiec_msa_md_median_family_income": sorted(
        {float(v) for v in examples["ffiec_msa_md_median_family_income"]} | {116_900.0}),
    "tract_median_age_of_housing_units": [float(v) for v in range(5, 75, 5)],
}
BANDS = {
    "debt_to_income_ratio": {15.0: "Below 20%", 25.0: "20% to 30%", 33.0: "30% to 36%",
                             55.0: "50% to 60%", 65.0: "Above 60%"},
    "applicant_age": {22.0: "Under 25", 30.0: "25 to 34", 40.0: "35 to 44", 50.0: "45 to 54",
                      60.0: "55 to 64", 70.0: "65 to 74", 78.0: "75 or older"},
}


def show_value(f, x):
    if f in C.CATEGORY_LABELS:
        return str(C.CATEGORY_LABELS[f].get(int(x), x))
    if f in BANDS and x in BANDS[f]:
        return BANDS[f][x]
    if f in ("loan_amount", "property_value", "ffiec_msa_md_median_family_income"):
        return f"${x:,.0f}"
    if f == "income":
        return f"${x:,.0f}k a year"
    if f == "loan_term":
        return f"{x / 12:.0f} years" if x % 12 == 0 else f"{x:.0f} months"
    if f in ("debt_to_income_ratio", "tract_to_msa_income_percentage"):
        return f"{x:.0f}%"
    if f == "loan_to_value_ratio":
        return f"{x:.1f}%"
    return f"{x:.0f} years"


def short(f):
    """Feature name without its unit, for sentences."""
    return re.sub(r"\s*\(.*?\)", "", C.FEATURE_LABELS[f])


def nearest(options, x):
    return min(options, key=lambda o: abs(o - x))


def field(feature, container, source, prefix):
    """One input widget, pre-filled from `source`."""
    label, key = C.FEATURE_LABELS[feature], f"{prefix}{feature}"
    if feature == "loan_to_value_ratio":  # typed exactly: grouping it into ranges hurt accuracy
        lo, hi = C.NUMERIC_RANGES[feature]
        return container.number_input(label, float(lo), float(hi), float(np.clip(source[feature], lo, hi)),
                                      step=1.0, format="%.1f", key=key)
    if feature in C.CATEGORICAL_FEATURES:
        options = list(engine.levels[feature])
        value = int(source[feature])
    else:
        options = OPTIONS[feature]
        value = nearest(options, source[feature])
    return container.selectbox(label, options, index=options.index(value),
                               format_func=lambda x: show_value(feature, x), key=key)


# ---------------------------------------------------------------- state
state = st.session_state
state.setdefault("inputs", DEFAULTS.copy())
state.setdefault("view", "form")


def clear_widgets(prefix):
    for k in [k for k in state.keys() if str(k).startswith(prefix)]:
        del state[k]


def load_random():
    r = examples.sample(1).iloc[0]
    state.inputs = {f: (int(r[f]) if f in C.CATEGORICAL_FEATURES else float(r[f])) for f in C.FEATURES}
    state.example_truth = "Denied" if int(r[C.TARGET]) == 1 else "Approved"
    # compare against what the dropdowns will show, to know whether the user edited the example
    state.loaded_example = {f: (x if f in C.CATEGORICAL_FEATURES or f == "loan_to_value_ratio"
                                else nearest(OPTIONS[f], x)) for f, x in state.inputs.items()}
    clear_widgets("in_")


def reset_form():
    state.inputs = DEFAULTS.copy()
    state.pop("example_truth", None)
    clear_widgets("in_")


def check_application():
    new = {f: state[f"in_{f}"] for f in C.FEATURES}
    loaded = state.get("loaded_example")
    if loaded is None or any(abs(float(new[f]) - float(loaded[f])) > 1e-9 for f in C.FEATURES):
        state.pop("example_truth", None)  # edited example: the real outcome no longer applies
    state.inputs = new
    state.view = "result"
    state.scroll_top = True
    clear_widgets("wi_")


def edit_application():
    state.view = "form"
    state.scroll_top = True
    clear_widgets("in_")


# ---------------------------------------------------------------- header
st.html("""<style>
.block-container {padding-top: 4.2rem; padding-bottom: 2rem; max-width: 1180px;}
</style>
<div style="color:#8a93a3;font-size:0.85rem;margin:0;">Dataset: HMDA 2024, Oregon mortgage applications (CFPB / FFIEC)</div>
<div style="font-size:2.1rem;font-weight:700;line-height:1.35;margin:0;">🏠 Manzoor Hai?</div>
<div style="color:#4a5568;margin:0 0 .6rem 0;">Check whether a mortgage is likely to be approved, and see why.</div>""")
if state.pop("scroll_top", False):  # new page view: start from the top
    st.components.v1.html("<script>const m=window.parent.document.querySelector('[data-testid=\"stMain\"]');"
                          "if(m){m.scrollTo(0,0);}</script>", height=0)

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



@st.cache_data(show_spinner=False)
def predict(row_tuple: tuple) -> float:
    x = pd.DataFrame([dict(zip(C.FEATURES, row_tuple))])
    for c in C.CATEGORICAL_FEATURES:
        x[c] = x[c].astype(int)
    return float(load_engine().predict(x)[0])


def as_row(values):
    return tuple(float(values[f]) for f in C.FEATURES)


# ================================================================ view 1: application form
if state.view == "form":
    b1, b2, _ = st.columns([1.3, 1, 4])
    b1.button("🎲 Try a real applicant", on_click=load_random, width="stretch")
    b2.button("↺ Reset", on_click=reset_form, width="stretch")

    GROUPS = {
        "💰 Loan": ["loan_amount", "loan_term", "loan_purpose", "loan_type", "lien_status",
                    "conforming_loan_limit", "open_end_line_of_credit", "interest_only_payment",
                    "balloon_payment"],
        "👤 Applicant": ["income", "debt_to_income_ratio", "applicant_age", "has_coapplicant",
                         "submission_of_application", "business_or_commercial_purpose"],
        "🏡 Property": ["property_value", "loan_to_value_ratio", "occupancy_type", "construction_method",
                        "total_units"],
        "📍 Neighbourhood": ["tract_to_msa_income_percentage", "ffiec_msa_md_median_family_income",
                            "tract_median_age_of_housing_units"],
    }
    left, right = st.columns(2)
    for title, column in zip(GROUPS, [left, right, left, right]):
        box = column.container(border=True)
        box.markdown(f"**{title}**")
        cols = box.columns(2)
        for i, f in enumerate(GROUPS[title]):
            field(f, cols[i % 2], state.inputs, "in_")
    st.button("Check my application", type="primary", on_click=check_application, width="stretch")
    st.stop()

# ================================================================ view 2: result
base = state.inputs
LEVERS = ["loan_amount", "property_value", "loan_term", "has_coapplicant", "income", "debt_to_income_ratio"]

top_left, top_right = st.columns([3, 2], gap="medium")
with top_left:
    box = st.container(border=True)
    box.markdown("**🔧 What if you change something?** The result updates straight away.")
    cols = box.columns(2)
    changes = {}
    for i, f in enumerate(LEVERS):
        picked = field(f, cols[i % 2], base, "wi_")
        shown = base[f] if f in C.CATEGORICAL_FEATURES else nearest(OPTIONS[f], base[f])
        if picked != shown:
            changes[f] = picked
    b1, b2 = box.columns(2)
    b1.button("↺ Undo changes", on_click=clear_widgets, args=("wi_",), disabled=not changes, width="stretch")
    b2.button("← Edit full application", on_click=edit_application, width="stretch")

v = {**base, **changes}
# Loan amount and property value also move the combined loan-to-value, so recalculate it.
if "loan_amount" in changes or "property_value" in changes:
    debt = base["loan_to_value_ratio"] / 100 * base["property_value"] + v["loan_amount"] - base["loan_amount"]
    v["loan_to_value_ratio"] = 100 * debt / v["property_value"]

errors, warns = validate(v)
if errors:
    with top_right:
        for e_ in errors:
            st.error(e_)
    st.stop()

p, p0 = predict(as_row(v)), predict(as_row(base))
approved = p < THRESH
with top_right:
    colour = ("#f0f9f4", "#9ad3b2", "#1e6b43") if approved else ("#fdf3f2", "#eeb4ad", "#9b2c22")
    st.html(f'<div style="background:{colour[0]};border:1px solid {colour[1]};color:{colour[2]};border-radius:12px;'
            f'padding:1rem 1.3rem;"><div style="font-size:2rem;font-weight:700;line-height:1.2;">'
            f'{"✅ Likely approved" if approved else "❌ Likely denied"}</div>'
            f'<div>Chance of approval <b>{1 - p:.1%}</b> &nbsp;·&nbsp; Chance of denial <b>{p:.1%}</b></div></div>')
    st.progress(min(max(p, 0.0), 1.0), text=f"Denial risk {p:.1%} (typical: {meta['denial_rate_train']:.0%})")
    if changes:
        diff = (p - p0) * 100
        move = "no change" if abs(diff) < 0.05 else f"{abs(diff):.1f} points {'higher' if diff > 0 else 'lower'}"
        st.info(f"Denial risk is **{move}** than your original {p0:.1%}.")
        if "loan_to_value_ratio" in v and v["loan_to_value_ratio"] != base["loan_to_value_ratio"]:
            st.caption(f"Combined loan-to-value is now {v['loan_to_value_ratio']:.1f}%.")
    elif "example_truth" in state:
        st.info(f"Real applicant. The actual outcome was **{state.example_truth}**.")
    st.caption(f"Marked as denied when the risk is {THRESH:.0%} or more.")
    for w in warns:
        st.warning(w)

with st.spinner("Working out the reasons…"):
    e = run_explanation(as_row(v), LIME_SEED, LIME_SAMPLES)

# ---------------------------------------------------------------- plain summary
st.subheader("In plain words")
up = e.shap_values[e.shap_values > 0].sort_values(ascending=False).head(3)
down = e.shap_values[e.shap_values < 0].sort_values().head(3)
good, bad = st.columns(2)
with good.container(border=True):
    st.markdown("**👍 Helping the application**")
    for f, x in down.items():
        st.markdown(f"- {short(f)}: **{show_value(f, v[f])}** (risk {abs(x) * 100:.1f} points lower)")
with bad.container(border=True):
    st.markdown("**👎 Hurting the application**")
    for f, x in up.items():
        st.markdown(f"- {short(f)}: **{show_value(f, v[f])}** (risk {x * 100:.1f} points higher)")
agree_txt = ("The two explanation methods largely agree here" if e.top3_agreement >= 2 / 3 else
             "The two explanation methods only partly agree here, so treat these reasons as a guide")
st.markdown(f"{agree_txt} (top-3 agreement {e.top3_agreement:.2f}, LIME fit R² {e.lime_r2:.2f}).")

# ---------------------------------------------------------------- charts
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


a, b = st.columns(2)
with a:
    st.subheader("SHAP")
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    bar(ax, e.shap_values, "SHAP: contribution to P(denied)", "Change in probability vs baseline")
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.caption("Orange pushes towards denial; blue pushes towards approval. Values add up exactly: "
               f"baseline {e.shap_base:.3f} + sum of contributions = {e.shap_recon:.3f}.")
with b:
    st.subheader("LIME")
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    bar(ax, e.lime_weights, "LIME: local surrogate weights for P(denied)", "Weight (probability scale)",
        rules=e.lime_rules)
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.caption("LIME tries thousands of slightly different applications and fits a simple model to the "
               "results near this one.")

with st.expander("Limitations of these explanations"):
    st.markdown("""
- These explanations describe **what the model learned from past data**, not the lender's actual reasons and not what *causes* a denial. Changing one input will not necessarily change a real decision.
- Important information lenders use, especially **credit score and credit history**, is not in the public data, so the model cannot see it. Its estimate can be far off for an individual.
- SHAP values depend on the reference (baseline) group of past applicants; LIME depends on random sampling and on how values are grouped into ranges, so its weights can change if that sampling changes.
- When features are related (for example loan amount and lien type), both methods may split credit between them in ways that are hard to interpret.
- The model is trained on Oregon applications from 2024 and may not apply elsewhere or in other years.
- The what-if panel changes only what you pick (and loan-to-value). In real life a bigger loan would also raise your debt-to-income, and adding a co-applicant would change your combined income.
""")

tab2, tab3 = st.tabs(["Diagnostics", "Agreement"])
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
    show.insert(0, "Input", [show_value(f, v[f]) for f in show.index])
    show["lime_rule"] = [e.lime_rules.get(f, "") for f in show.index]
    show.index = [C.FEATURE_LABELS[f] for f in show.index]
    show = show.rename(columns={"shap": "SHAP value", "lime": "LIME weight", "shap_rank": "SHAP rank",
                                "lime_rank": "LIME rank", "lime_rule": "LIME rule"})
    st.dataframe(show, width="stretch")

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

st.caption("Educational project, not financial advice. Race, ethnicity, sex and neighbourhood minority share "
           "are deliberately not used by the model.")
