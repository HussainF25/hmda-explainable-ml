"""Build the project report (reports/Project2_Report.docx) from the saved results.

Numbers in tables are read from experiments/; narrative text interprets them.
Run:  python reports/build_report.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402

EXP, FIG = ROOT / "experiments", ROOT / "reports" / "figures"
meta = json.loads((ROOT / "artifacts" / "metadata.json").read_text())
cv = pd.read_csv(EXP / "model_comparison_cv.csv")
test = pd.read_csv(EXP / "test_metrics.csv")
ev = pd.read_csv(EXP / "explanations_eval_50.csv")
evs = pd.read_csv(EXP / "explanations_summary.csv", index_col=0)
cases = json.loads((EXP / "representative_cases.json").read_text())
stab = json.loads((EXP / "seed_stability.json").read_text())
stab_rows = pd.read_csv(EXP / "seed_stability.csv")
abl = pd.read_csv(EXP / "lime_ablation.csv")
clog = pd.read_csv(EXP / "cleaning_log.csv")
audit = pd.read_csv(EXP / "leakage_audit.csv")
gimp = pd.read_csv(EXP / "shap_global_importance.csv", index_col=0)["mean_abs_shap"]
L = C.FEATURE_LABELS

doc = Document()
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)


def h(text, level=1):
    doc.add_heading(text, level=level)


def p(text, bold_prefix=None, italic=False):
    para = doc.add_paragraph()
    if bold_prefix:
        para.add_run(bold_prefix).bold = True
    r = para.add_run(text); r.italic = italic
    return para


def bullets(items):
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


def table(df, decimals=3, col_width=None):
    df = df.copy()
    t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Light Grid Accent 1"
    for i, c in enumerate(df.columns):
        t.rows[0].cells[i].text = str(c)
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(row):
            if isinstance(v, float):
                v = f"{v:.{decimals}f}" if abs(v) >= 10 ** -decimals or v == 0 else f"{v:.1e}"
            cells[i].text = str(v)
    for row in t.rows:
        for c in row.cells:
            for par in c.paragraphs:
                for run in par.runs:
                    run.font.size = Pt(9)
    doc.add_paragraph()


def fig(name, caption, width=6.3):
    doc.add_picture(str(FIG / name), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp = doc.add_paragraph(caption); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.runs[0].italic = True; cp.runs[0].font.size = Pt(9)


def todo(text):
    para = doc.add_paragraph(); r = para.add_run(f"[TO FILL IN: {text}]")
    r.bold = True; r.font.color.rgb = RGBColor(0xC0, 0x30, 0x30)


# ------------------------------------------------------------------ title
doc.add_heading("Explaining Mortgage Denials: An Explainable ML Application on HMDA 2024 Data", 0)
p("Machine Learning, Project 2: Building and Deploying an Explainable ML Application")
todo("team member names and student IDs, course section, submission date")

fm = meta["final_model"]
FM = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "random_forest": "Random forest"}[fm]
NAMES = {"logistic_regression": "Logistic regression", "random_forest": "Random forest",
         "xgboost": "XGBoost", "lightgbm": "LightGBM"}
fin_t = test[(test.model == fm) & (test.threshold == "0.5")].iloc[0]
fin_o = test[(test.model == fm) & (test.threshold != "0.5")].iloc[0]
lr_t = test[(test.model == "logistic_regression") & (test.threshold == "0.5")].iloc[0]
lr_o = test[(test.model == "logistic_regression") & (test.threshold != "0.5")].iloc[0]
gain = meta["test_auc_gain_vs_logreg"]
cvi = cv.set_index("model")
n_cfg = int(cv.n_configs.sum())

h("Summary", 1)
p(f"We predict whether a US mortgage application is denied using public Home Mortgage Disclosure Act (HMDA) data "
  f"for Oregon, 2024. After cleaning and a leakage audit, we model a 50,000-row stratified sample with 23 "
  f"pre-decision features. A grid-searched {FM} model reaches a test ROC-AUC of {fin_t.roc_auc:.3f}, against "
  f"{lr_t.roc_auc:.3f} for an interpretable logistic regression (ΔAUC {gain['mean']:+.3f}, 95% bootstrap CI "
  f"{gain['ci95'][0]:.3f} to {gain['ci95'][1]:.3f}). The model is deployed as a Streamlit app that loads saved "
  f"artifacts and explains every prediction with SHAP and LIME. Across 50 random test applications, SHAP "
  f"reconstructs the predicted probability exactly (maximum error {ev.shap_abs_error.max():.0e}). LIME's local "
  f"surrogate fits only moderately (median R² {evs.loc['lime_r2','median']:.2f}). The two methods share "
  f"{evs.loc['top3_agreement','mean']:.2f} of their top-3 features on average, and when they share a feature "
  f"they almost always agree on its direction ({evs.loc['directional_agreement','mean']:.2f}).")

# ------------------------------------------------------------------ 1 modelling
h("1. Modelling workflow", 1)
h("1.1 Problem and why explanations matter", 2)
p("Lenders in the United States must report almost every mortgage application under HMDA, including the outcome. "
  "We frame a binary task: given what is known when an application is filed, estimate the probability that it "
  "is denied. Explanations matter here in practice. US adverse-action rules (ECOA / Regulation B) require "
  "lenders to tell denied applicants the principal reasons, and model-risk guidance expects lenders to "
  "understand what drives their models. A prediction alone is therefore of limited use; the reasons are what "
  "an applicant, a loan officer or an auditor would act on.")

h("1.2 Dataset", 2)
bullets([
    "Source: CFPB/FFIEC HMDA Data Browser API. Oregon, 2024, action_taken ∈ {1 originated, 3 denied}. "
    "The data is US public data. 99,895 rows and 99 columns.",
    "Target: denied = 1 if action_taken = 3. Prevalence 18.5%.",
    f"Final modelling data: a stratified random sample of {C.SAMPLE_SIZE:,} cleaned rows (seed 42). The team "
    "chose this cap to keep tuning and explanation runs fast; it is double the 25,000-row minimum. Split 80/20 "
    "stratified into 40,000 training and 10,000 test rows.",
    "23 useful input features (10 numeric, 13 categorical), all known before the lender's decision. See Table 2.",
])
table(clog.rename(columns={"step": "Cleaning step", "rows_remaining": "Rows remaining"}))

feat_rows = [(L[f], "numeric" if f in C.NUMERIC_FEATURES else "categorical") for f in C.FEATURES]
p("Table 2. Input features used by every model.", italic=True)
table(pd.DataFrame(feat_rows, columns=["Feature", "Type"]))

h("1.3 EDA, cleaning and leakage audit", 2)
p("Cleaning uses fixed, domain-based rules only (no statistics learned from the data), so applying them before "
  "the split cannot leak test information:")
bullets([
    "HMDA bands were converted to numbers. Debt-to-income is reported as bands (<20%, 20–30%, 30–36%, then "
    "exact values 36–49%, 50–60%, >60%) and age as bands; each band is mapped to its midpoint so the variable "
    "stays ordered. 'Exempt' rows from partially exempt lenders (0.6%) carry no data and were removed.",
    "Complete-case analysis on the core financial fields. Missingness is outcome-dependent: loan-to-value is "
    "missing for 11.7% of denials but 4.7% of approvals, because applications that stop early never get an "
    "appraisal. Imputing would let the model learn 'missing ⇒ denied', which is a process artefact.",
    "Plausibility caps (for example income > 0, LTV ≤ 150%) and 1–4 unit dwellings only. Duplicates were dropped.",
])
p("Leakage audit. ", bold_prefix=None)
p("Several HMDA fields are only filled in after a decision. Including them would give near-perfect but useless "
  "accuracy. The audit below shows the evidence for each exclusion. Protected attributes (race, ethnicity, sex) "
  "and the neighbourhood minority share were excluded on fairness grounds. Lender identifiers were excluded as "
  "IDs. The automated-underwriting and credit-score-model fields were excluded because they describe the "
  "lender's process, are unknown to an applicant, and their 'not applicable' codes are outcome-correlated.")
table(audit.rename(columns={"approved": "Approved", "denied": "Denied"}))
fig("05_leakage_audit.png", "Figure 1. Post-decision fields behave completely differently for denials, so they were removed.", 5.5)
p("Main EDA findings (training split only):")
bullets([
    "Debt-to-income is the strongest single signal (Spearman ρ = 0.27). Denial rates are about 10% for DTI "
    "33–49%, rise to 34% for DTI 50–60%, and reach 87% above 60%. Very low DTI (<20%) is also riskier (21%), "
    "probably because these are often small home-equity loans with little documented income.",
    "Loan purpose matters a lot: home purchases are denied 7% of the time, against 27–36% for home improvement, "
    "cash-out refinance and 'other'. Subordinate liens and HELOCs carry roughly double the denial rate of first "
    "liens.",
    "Only loan amount vs lien status is strongly correlated (|ρ| = 0.70), so there is little redundancy among "
    "the 23 features.",
])
fig("03_denial_rate_by_category.png", "Figure 2. Denial rate by category (dashed line: overall 18.5%).")

h("1.4 Models and hyperparameter search", 2)
p("All tuning used GridSearchCV with 5-fold stratified cross-validation (shuffled, seed 42) on the training set "
  "only. The test set was used once, at the end. Selection metric: ROC-AUC, which is threshold-free and robust to "
  "the 18.5% imbalance. PR-AUC, log loss and F1 were recorded as well. No class weighting was used.")
bullets([
    "Interpretable baseline: logistic regression. Loan amount, income and property value are log-transformed "
    "(np.log1p) and the 13 categorical features are one-hot encoded with pd.get_dummies (drop_first=True). The "
    "dummy columns are fixed from the training set, and the test set (and any new input) is reindexed to exactly "
    "those columns, so no information flows from test to train. StandardScaler and LogisticRegression form a "
    "Pipeline, so the scaler is refitted inside every CV training fold. Grid: C ∈ {0.001, 0.01, 0.1, 1, 10, 100} "
    "(6 configurations).",
    "Black box 1: Random forest. Grid: n_estimators ∈ {200, 400} × max_depth ∈ {8, 12, 16, None} "
    "(8 configurations).",
    "Black box 2: XGBoost. Grid: n_estimators ∈ {300, 600} × max_depth ∈ {3, 5, 7} × learning_rate ∈ "
    "{0.05, 0.1} (12 configurations).",
    "Black box 3: LightGBM. Grid: n_estimators ∈ {300, 600} × max_depth ∈ {4, 6, 8} × learning_rate ∈ "
    "{0.05, 0.1} (12 configurations).",
    f"All {n_cfg} configurations are logged to MLflow (experiments/mlflow.db) and exported to CSV "
    "(experiments/cv_results_*.csv).",
])
cvt = cv[["model", "cv_roc_auc", "cv_roc_auc_std", "cv_pr_auc", "cv_log_loss", "n_configs", "best_params"]].copy()
cvt["model"] = cvt.model.map(NAMES)
cvt["best_params"] = cvt.best_params.apply(lambda s_: ", ".join(f"{k.replace('clf__', '')}={v}" for k, v in json.loads(s_).items()))
cvt.columns = ["Model", "CV ROC-AUC", "± sd", "CV PR-AUC", "CV log loss", "# configs", "Best grid point"]
p("Table 3. Best configuration per family (5-fold CV on 40,000 training rows).", italic=True)
table(cvt, 4)
bb = cv[cv.model != "logistic_regression"].sort_values("cv_roc_auc", ascending=False)
runner = bb.iloc[1]
p(f"Final model choice. {FM} had the best mean CV ROC-AUC ({cvi.loc[fm, 'cv_roc_auc']:.4f} ± "
  f"{cvi.loc[fm, 'cv_roc_auc_std']:.4f}) and the best CV log loss ({cvi.loc[fm, 'cv_log_loss']:.4f}). "
  f"{NAMES[runner.model]} was within one standard deviation ({runner.cv_roc_auc:.4f}), so the boosted models are "
  f"practically tied; we follow the pre-set rule of choosing the best CV ROC-AUC. Chosen hyperparameters: "
  + ", ".join(f"{k} = {v}" for k, v in meta["best_params"].items()) + ".")
p(f"Decision threshold. Because denials are the minority class, we also report the threshold that maximises F1 "
  f"on out-of-fold training predictions. These come from a manual 5-fold StratifiedKFold loop: each fold's model "
  f"is fitted on the other four folds and predicts the held-out fold. The test set is never used. For {FM} the "
  f"threshold is {meta['decision_threshold_f1_oof']:.2f}. The app uses it to label outcomes and always shows the "
  "probability as well.")

h("1.5 Test-set performance", 2)
tt = test.copy(); tt["model"] = tt.model.map(NAMES)
tt.columns = ["Model", "Threshold", "ROC-AUC", "PR-AUC", "Log loss", "Accuracy", "Precision", "Recall", "F1"]
p("Table 4. Held-out test set (10,000 applications, used once).", italic=True)
table(tt)
best_test = test[test.threshold == "0.5"].sort_values("roc_auc", ascending=False).iloc[0]
p(f"{FM} on test: ROC-AUC {fin_t.roc_auc:.3f}, PR-AUC {fin_t.pr_auc:.3f} (prevalence 0.185), log loss "
  f"{fin_t.log_loss:.3f}. At its OOF-F1 threshold it reaches precision {fin_o.precision:.2f}, recall "
  f"{fin_o.recall:.2f} and F1 {fin_o.f1:.2f}. The test AUC is within {abs(fin_t.roc_auc - cvi.loc[fm, 'cv_roc_auc']):.3f} "
  "of the CV estimate, so there is no sign of overfitting to the validation folds."
  + (f" On the test set {NAMES[best_test.model]} scores slightly higher (ROC-AUC {best_test.roc_auc:.3f}); the "
     "difference is smaller than the CV standard deviation, and choosing on test results would be selection on "
     "the test set, so we keep the CV-based choice." if best_test.model != fm else ""))

h("1.6 Accuracy vs interpretability", 2)
p(f"The black box gains ΔAUC = {gain['mean']:+.3f} (95% bootstrap CI {gain['ci95'][0]:.3f} to {gain['ci95'][1]:.3f}). "
  f"PR-AUC rises from {lr_t.pr_auc:.2f} to {fin_t.pr_auc:.2f}, log loss falls from {lr_t.log_loss:.3f} to "
  f"{fin_t.log_loss:.3f}, and at each model's OOF-F1 threshold F1 rises from {lr_o.f1:.2f} to {fin_o.f1:.2f} "
  f"(recall {lr_o.recall:.2f} → {fin_o.recall:.2f} at higher precision, {lr_o.precision:.2f} → {fin_o.precision:.2f}).")
p("Is this worth losing built-in interpretability? We argue yes, with conditions:")
bullets([
    "The gain is large and certain (the CI excludes zero by a wide margin). It mainly comes from non-linear "
    "effects that a linear model cannot represent without manual feature engineering: the sharp jump in denial "
    "risk above 50% DTI, the U-shape at very low DTI, and interactions between lien status, loan purpose, loan "
    "type and LTV.",
    "In a denial setting, a more accurate probability means fewer wrongly denied and wrongly approved applicants, "
    "which is itself a fairness and consumer-protection benefit.",
    "The interpretability loss is partly recovered with post-hoc explanations. SHAP is exact for tree models "
    "(Section 3), so each decision's reasons can be audited.",
    "The case against: post-hoc explanations describe the model, not the lender's actual reasoning, and LIME in "
    "particular can be unreliable (Section 3). In a regulated production setting we would keep the logistic "
    "model as a challenger and use SHAP rather than LIME for adverse-action reasons.",
])

# ------------------------------------------------------------------ 2 explainability
h("2. Explainability: implementation", 1)
p(f"Both methods explain exactly the same output: the {FM} probability of denial, P(denied | x), on the "
  "probability scale (0–1). Both are expressed over the same 23 original input features. The tree models use "
  "integer codes for categoricals instead of one-hot columns, so each original feature has exactly one SHAP value "
  "and one LIME weight, and no mapping back from encoded columns is needed. A single module (src/explain.py) "
  "is used by both the app and the evaluation, so the reported numbers are what users see.")
bullets([
    "SHAP: TreeExplainer with interventional perturbation against a fixed background of 200 training rows and "
    "model_output = 'probability'. The baseline (expected value) is the mean predicted probability over the "
    f"background ({ev.shap_base.iloc[0]:.3f}). Baseline + Σ SHAP reconstructs the predicted probability, and the "
    "app reports the absolute reconstruction error.",
    "LIME: LimeTabularExplainer built from 5,000 training rows, with quartile discretisation of numeric features "
    "and frequency-based sampling of categoricals; 5,000 perturbations per explanation, seed 42. All of LIME's "
    "random states (sampler, ridge fit and the discretiser that samples within bins) are reset for every "
    "explanation, so an explanation depends only on the applicant and the seed. The weighted ridge surrogate's "
    "R² (exp.score) is the local weighted fidelity. The app also shows the surrogate's prediction at the instance "
    "next to the black-box prediction.",
    "Agreement: features are ranked by |SHAP| and |LIME weight|. Top-3 agreement = |top-3 SHAP ∩ top-3 LIME| / 3. "
    "Directional agreement = the share of shared features with the same sign. It is meaningful because a positive "
    "value means 'pushes towards denial' in both methods. We also report the Spearman correlation of absolute "
    "importances over all 23 features.",
])
gtop = ", ".join(L[f] for f in gimp.index[:3])
fig("shap_global_beeswarm.png", f"Figure 3. Global SHAP view (1,000 test rows): {gtop} dominate.", 5.2)

# ------------------------------------------------------------------ 3 evaluation
h("3. Evaluation of explanations (50 random test observations)", 1)
p(f"50 observations were drawn at random from the held-out test set (seed 42). {int(ev.y_true.sum())} of them are "
  f"actual denials, and the predicted probabilities range from {ev.p_denied.min():.2f} to {ev.p_denied.max():.2f}.")
s = evs.copy()
s.index = ["LIME local fidelity (R²)", "|black-box − LIME surrogate| at x", "SHAP |reconstruction error|",
           "Top-3 feature agreement", "Directional agreement (shared features)", "Spearman ρ of |importance| (all 23)"]
s = s.reset_index().rename(columns={"index": "Metric", "count": "n"})
p("Table 5. Summary statistics over the 50 observations.", italic=True)
table(s[["Metric", "n", "mean", "median", "std", "min", "max"]], 3)
agree_counts = ev.n_shared_top3.value_counts().reindex([0, 1, 2, 3], fill_value=0)
n_dir = int(evs.loc['directional_agreement', 'count'])
p(f"Distribution of shared top-3 features: 0 shared in {agree_counts[0]} cases, 1 in {agree_counts[1]}, "
  f"2 in {agree_counts[2]} and 3 in {agree_counts[3]}. "
  + (f"Every case shares at least one feature, so directional agreement is defined for all {n_dir}."
     if agree_counts[0] == 0 else
     f"Directional agreement is undefined for the {agree_counts[0]} cases with no shared feature, so it is "
     f"averaged over {n_dir}."))
fig("eval_distributions.png", "Figure 4. LIME fidelity, SHAP error, top-3 overlap, and fidelity vs predicted probability.")
r2a = ev[["lime_r2", "top3_agreement"]].corr().iloc[0, 1]
lt = ev.top3_lime.str.split("|").explode().value_counts()
stp = ev.top3_shap.str.split("|").explode().value_counts()
p("Interpretation:")
bullets([
    f"SHAP is exact. The reconstruction error is at floating-point level (mean {ev.shap_abs_error.mean():.1e}, "
    f"max {ev.shap_abs_error.max():.1e}), as theory predicts for TreeExplainer on the probability scale.",
    f"LIME's surrogate is only a moderate local approximation: mean R² {evs.loc['lime_r2','mean']:.2f}, with "
    f"{int((ev.lime_r2 < 0.2).sum())} of 50 cases below 0.2 and only {int((ev.lime_r2 >= 0.4).sum())} at or above "
    f"0.4. Its prediction at the instance is off by {evs.loc['lime_abs_pred_gap','mean']:.2f} on average. Fidelity "
    f"and agreement are only weakly related (r = {r2a:.2f}): a better LIME fit does not by itself mean LIME and "
    "SHAP pick the same features.",
    f"Both methods find the same main drivers. SHAP's most frequent top-3 features are {L[stp.index[0]]} "
    f"({stp.iloc[0]}/50), {L[stp.index[1]]} ({stp.iloc[1]}/50) and {L[stp.index[2]]} ({stp.iloc[2]}/50). For LIME "
    f"they are {L[lt.index[0]]} ({lt.iloc[0]}/50), {L[lt.index[1]]} ({lt.iloc[1]}/50) and {L[lt.index[2]]} "
    f"({lt.iloc[2]}/50). The systematic difference is that LIME often puts occupancy "
    f"({int(lt.get('occupancy_type', 0))}/50) in its top-3, which SHAP never puts in its top-3 "
    f"({int(stp.get('occupancy_type', 0))}/50). Almost all applicants hold the common value (principal residence), "
    "and LIME's weight measures what happens when perturbations flip it to a rare, riskier value (investment or "
    "second home), not what this value contributes for this applicant.",
])

h("3.1 Representative cases", 2)
c1, c2, c3 = cases["high_fidelity_strong_agreement"], cases["low_lime_fidelity"], cases["lime_shap_disagreement"]


def fv(case, feat, kind):
    for r in case["top_features"]:
        if r["feature"] == feat:
            return r[kind]
    return float("nan")


def lbl(names):
    return ", ".join(L[f] for f in names.split("|"))


p("Case 1: High LIME fidelity with strong agreement. ", bold_prefix=None)
p(f"Test row {c1['test_index']} (actual: {'denied' if c1['y_true'] else 'approved'}). P(denied) = "
  f"{c1['p_denied']:.3f}. LIME R² = {c1['lime_r2']:.2f} (the highest among cases with strong agreement), top-3 "
  f"agreement {c1['top3_agreement']:.2f}, directional agreement {c1['directional_agreement']:.1f}. The applicant "
  f"earns ${c1['features']['income']:.0f}k with DTI above 60% and LTV of {c1['features']['loan_to_value_ratio']:.1f}% "
  f"on a ${c1['features']['loan_amount']/1000:.0f}k purchase. SHAP top-3: {lbl(c1['top3_shap'])}; LIME top-3: "
  f"{lbl(c1['top3_lime'])}. Both put DTI first (SHAP {fv(c1, 'debt_to_income_ratio', 'shap'):+.3f}, LIME "
  f"{fv(c1, 'debt_to_income_ratio', 'lime'):+.3f}) and agree that high LTV adds risk. Why they agree: the "
  "prediction is driven by a few strong, monotone effects that sit in extreme quartile bins (DTI > 48, LTV > 89.9), "
  "so a linear model over 'in this bin or not' captures them well. They still differ in size: SHAP gives DTI "
  f"almost all of the {c1['p_denied'] - ev.shap_base.iloc[0]:+.2f} move away from the baseline, while LIME spreads "
  "it more evenly and even gives loan purpose (home purchase) a large negative weight. LIME's surrogate predicts "
  f"{c1['lime_surrogate_pred']:.2f} against the model's {c1['p_denied']:.2f}: a linear surrogate cannot reproduce "
  "the saturation near 1, which SHAP's exact decomposition does.")
fig(c1["figure"], "Figure 5. Case 1: SHAP vs LIME for a high-fidelity, high-agreement case.", 5.8)

p("Case 2: Low LIME fidelity. ", bold_prefix=None)
p(f"Test row {c2['test_index']} (actual: {'denied' if c2['y_true'] else 'approved'}). P(denied) = "
  f"{c2['p_denied']:.3f}, but the LIME surrogate predicts {c2['lime_surrogate_pred']:.3f}, with R² = "
  f"{c2['lime_r2']:.3f} (the lowest of the 50). This is a ${c2['features']['loan_amount']/1000:.0f}k refinance for "
  f"an applicant earning ${c2['features']['income']:.0f}k, with DTI {c2['features']['debt_to_income_ratio']:.0f}% "
  f"and LTV {c2['features']['loan_to_value_ratio']:.0f}%: a mid-range, low-risk profile. SHAP top-3: "
  f"{lbl(c2['top3_shap'])}; LIME top-3: {lbl(c2['top3_lime'])} (agreement {c2['top3_agreement']:.2f}). On the "
  f"shared feature they agree closely (DTI: SHAP {fv(c2, 'debt_to_income_ratio', 'shap'):+.3f}, LIME "
  f"{fv(c2, 'debt_to_income_ratio', 'lime'):+.3f}). Why fidelity is low:")
bullets([
    "LIME's tabular sampler draws perturbations from the whole training distribution, not from a small "
    "neighbourhood. With 23 features the default kernel width (0.75·√23 ≈ 3.6) gives most samples similar "
    "weights, so the 'local' surrogate is close to a global linear fit of a highly non-linear model.",
    "This applicant's numeric values fall in middle quartile bins (DTI 33–41, LTV 75–90), where the model is flat. "
    "Most variation in the perturbed sample comes from elsewhere (for example random switches to investment "
    "property or manufactured housing), which the ridge model attributes to those binary flips.",
    "For low-risk points the model's probability is bounded near 0 while perturbations reach high-risk regions; "
    "a linear model cannot fit that floor, which pushes the surrogate prediction upwards.",
])
fig(c2["figure"], "Figure 6. Case 2: low LIME fidelity.", 5.8)

p("Case 3: Substantial disagreement between LIME and SHAP. ", bold_prefix=None)
p(f"Test row {c3['test_index']} (actual: {'denied' if c3['y_true'] else 'approved'}). P(denied) = "
  f"{c3['p_denied']:.3f}, but LIME's surrogate predicts {c3['lime_surrogate_pred']:.3f} (R² {c3['lime_r2']:.2f}). "
  f"This is a ${c3['features']['loan_amount']/1000:.0f}k home-improvement HELOC (subordinate lien) on a "
  f"${c3['features']['property_value']/1000:.0f}k home, with combined LTV {c3['features']['loan_to_value_ratio']:.0f}% "
  f"and DTI {c3['features']['debt_to_income_ratio']:.0f}% (the 50–60% band). Only DTI appears in both top-3 lists "
  f"(agreement {c3['top3_agreement']:.2f}). SHAP: {lbl(c3['top3_shap'])}. LIME: {lbl(c3['top3_lime'])}. The two also "
  f"disagree on the HELOC: SHAP says it lowers risk ({fv(c3, 'open_end_line_of_credit', 'shap'):+.3f}), LIME says "
  f"it raises it ({fv(c3, 'open_end_line_of_credit', 'lime'):+.3f}). Reasons:")
bullets([
    f"Discretisation. LIME's top bin 'DTI > 48' lumps 49%, 50–60% and >60% together, and the >60% group has an 87% "
    f"denial rate. LIME's DTI weight ({fv(c3, 'debt_to_income_ratio', 'lime'):+.3f}) therefore carries the risk of "
    f"the whole bin, far more than this applicant's DTI contributes according to SHAP "
    f"({fv(c3, 'debt_to_income_ratio', 'shap'):+.3f}). This is also why the surrogate overshoots the model's "
    "prediction so much.",
    "Different reference points. SHAP compares the applicant with a background of typical applicants. LIME's "
    "weights compare 'has this category' with everything else in the perturbation cloud. HELOCs are riskier on "
    "average (30% vs 13% denial), which LIME picks up, but for this particular applicant (moderate LTV, small loan) "
    "the model gives the HELOC a slightly protective effect, which SHAP reports.",
    "Correlated features. Lien status, open-end credit, loan purpose and loan amount are strongly linked. SHAP "
    "(interventional) and LIME (independent sampling) split credit among correlated features differently.",
])
fig(c3["figure"], "Figure 7. Case 3: LIME and SHAP disagree.", 5.8)

h("3.2 LIME sensitivity to discretisation (additional check)", 2)
p("To test these explanations, we re-ran LIME on the same 50 cases with decile discretisation and with no "
  "discretisation (SHAP unchanged):")
at = abl.copy(); at.columns = ["LIME configuration", "R² mean", "R² median", "Top-3 agreement", "Directional", "DTI in LIME top-3 (of 50)"]
table(at)
ab = abl.set_index("config")
q, d, cn = ab.iloc[0], ab.iloc[1], ab.iloc[2]
p(f"Deciles lower the fit (R² {q.lime_r2_mean:.2f} → {d.lime_r2_mean:.2f}) because each binary feature explains "
  f"less, while top-3 agreement moves from {q.top3_agreement_mean:.2f} to {d.top3_agreement_mean:.2f}. Continuous "
  f"LIME has the best fit (R² {cn.lime_r2_mean:.2f}) and the highest top-3 overlap ({cn.top3_agreement_mean:.2f}), "
  f"but its weights are per-unit slopes, so their signs and sizes depend on each feature's units and directional "
  f"agreement drops to {cn.directional_mean:.2f}. No setting is uniformly better. LIME's explanations depend "
  "strongly on a design choice that a user never sees. The app uses the default (quartile) setting, and this "
  "sensitivity is listed among its limitations.")

h("3.3 Seed stability", 2)
p(f"For one observation (test row {stab['test_index']}, P(denied) = {stab_rows.p_denied.iloc[0]:.3f}, chosen as "
  f"the case with median LIME fidelity) we generated LIME explanations with seeds 0–4.")
sr = stab_rows[["seed", "lime_r2", "surrogate_pred", "top3"]].copy()
sr["top3"] = sr.top3.apply(lambda s_: ", ".join(L[f] for f in s_.split("|")))
sr.columns = ["Seed", "LIME R²", "Surrogate prediction", "Top-3 features (by |weight|)"]
table(sr)
fig("seed_stability.png", "Figure 8. LIME weights for the same applicant under five random seeds.", 5.5)
freq = ", ".join(f"{L[k]} ({v}/5)" for k, v in stab["top3_feature_frequency"].items())
always = [L[k] for k, v in stab["top3_feature_frequency"].items() if v == 5]
cvw = stab["weight_cv_top5"]
p(f"Findings. {' and '.join(always)} are in the top-3 under every seed, with stable weights (coefficients of "
  f"variation {', '.join(f'{L[k]} {cvw[k]:.2f}' for k, v in stab['top3_feature_frequency'].items() if v == 5 and k in cvw)}). "
  f"The third place changes between seeds, so the top-3 sets are not identical across all seeds (mean pairwise "
  f"Jaccard {stab['mean_pairwise_jaccard_top3']:.2f} for top-3, {stab['mean_pairwise_jaccard_top5']:.2f} for "
  f"top-5). Frequency in top-3: {freq}. The full weight vectors are strongly rank-correlated between seeds "
  f"(mean Spearman ρ = {stab['mean_spearman_between_seeds']:.2f}), and R² is stable ({stab['lime_r2_mean']:.3f} ± "
  f"{stab['lime_r2_std']:.3f}). The instability is concentrated in small, nearly tied weights for rare binary "
  "categoricals, which SHAP considers unimportant. A user can trust LIME's leading features but not the order "
  "of the next ones. SHAP (TreeExplainer) is deterministic. The app fixes the LIME seed (42) and sample size "
  "(5,000), so the same applicant always gets the same explanation.")

# ------------------------------------------------------------------ 4 app & deployment
h("4. Application and deployment", 1)
h("4.1 Interface design", 2)
bullets([
    "Two views. The first is an application form grouped into Loan, Applicant, Property and Neighbourhood. "
    "Categorical codes are shown as plain labels, and numeric inputs are dropdowns of realistic ranges (DTI and "
    "age use the HMDA bands; LTV is typed exactly). A button loads a real held-out applicant, and the app shows "
    "that applicant's actual outcome for comparison.",
    "Validation: every input is limited to the training range, the loan amount may be at most 150% of the "
    "property value, loan ÷ value is checked against combined LTV, and loans above 15× income get a warning "
    "because they lie outside the training data.",
    "Verdict first. The result view opens with 'Likely approved / Likely denied' (using the OOF-F1 threshold), the "
    "chances of approval and denial, and a risk bar against the typical denial rate.",
    "What-if panel: the applicant can change loan amount, property value, term, income, DTI or co-applicant and "
    "see the new risk and the change in points straight away (LTV is recalculated). Undo and 'Edit full "
    "application' return to the original.",
    "'In plain words': the three factors helping and hurting the application, in percentage points of risk, plus "
    "a statement of how far SHAP and LIME agree.",
    "Side-by-side SHAP and LIME bar charts on the same probability scale, coloured by direction, with LIME's rules "
    "(for example 'DTI > 48'), and an expander with the limitations written for a non-technical user.",
    "Diagnostics tab: LIME R², black-box vs surrogate prediction and their gap; SHAP baseline, sum, reconstructed "
    "output, absolute error and the stated scale (probability of denial); per-feature table. Agreement tab: top-3 "
    "agreement, directional agreement and both top-3 lists.",
])
todo("insert 2–3 screenshots of the deployed app (form, Explanations tab, Diagnostics tab)")

h("4.2 Deployment architecture and MLOps practices", 2)
bullets([
    "Training and serving are separated. Offline scripts (src/train.py, src/build_explainers.py) write "
    "versioned artifacts to artifacts/: model.joblib, the SHAP background sample, the LIME training sample, "
    "explainer_config.json, category_levels.json, metadata.json (features, threshold, library versions, "
    "metrics) and example inputs. At start-up the app loads the model and rebuilds both explainers "
    "deterministically from these files (no fitting), caching them once per server process with "
    "st.cache_resource. No training code runs when a user asks for a prediction.",
    "A single source of truth: src/config.py defines features, labels and validation ranges, and "
    "src/explain.py is the one explanation engine. The app and the offline evaluation therefore cannot drift "
    "apart.",
    f"Experiment tracking: MLflow (SQLite backend in the repo) records all {n_cfg} grid configurations with parameters, "
    "CV metrics and timings, plus a final run with test metrics. CSV exports sit alongside for readers without "
    "MLflow.",
    "Reproducibility: pinned dependencies (requirements.txt for the app, requirements-dev.txt for the "
    "pipeline), seed 42 everywhere, a raw-data download script against the official API, the exact 50k sample "
    "and train/test split committed, and a one-command pipeline (scripts/run_pipeline.sh).",
    "Hosting: Streamlit Community Cloud, building directly from the GitHub repository (main file "
    "app/streamlit_app.py, Python 3.13).",
])
h("4.3 Deployment challenges and resolutions", 2)
bullets([
    "Python-version breakage of pickled explainers: we first saved the LIME explainer with cloudpickle "
    "(standard pickle cannot serialise its local kernel function). The app was built on Python 3.13 but "
    "deployed on Streamlit Cloud with Python 3.14, where the unpickled explainer crashed ('numpy.float64 object "
    "is not callable' inside LIME's discretiser, because lambdas pickled by value do not survive a Python "
    "upgrade). Resolved by saving each explainer's defining data and settings (background/training samples, "
    "category levels, explainer_config.json) instead of pickles and rebuilding the explainers at start-up. "
    "This is deterministic: re-running the 50-case evaluation gave identical numbers, and the app was tested "
    "on both 3.13 and 3.14.",
    "Order-dependent LIME explanations: LIME's quartile discretiser keeps its own random state, which was not "
    "reset between explanations, so the same applicant could get slightly different LIME weights depending on "
    "what had been explained before in the same process. Resolved by resetting all of LIME's random states "
    "(explainer, ridge base and discretiser) from the fixed seed before every explanation; we verified that "
    "repeated explanations are now identical.",
    "Version coupling for the model: library versions are pinned exactly in requirements.txt and recorded in "
    "metadata.json.",
    "LIME and HMDA category codes: LIME expects categoricals as 0..k−1 indices, but HMDA uses codes such as "
    "31/32 for refinance types. Resolved with an explicit encode/decode layer (to_lime_space / "
    "from_lime_space) so LIME perturbs valid categories and the model always receives real codes.",
    "Widget state in Streamlit: loading an example did not refresh widgets that had keys. Resolved by clearing "
    "widget state before re-rendering the form.",
    "Building the LIME package failed under the system Python's setuptools. Resolved by using an isolated "
    "virtual environment.",
])
todo("add any issues met during the actual Streamlit Cloud deployment")

# ------------------------------------------------------------------ 5 links & team
h("5. Links and team notes", 1)
todo("Deployed app URL (Streamlit Community Cloud)")
todo("GitHub repository URL")
h("Individual contributions", 2)
todo("one line per member: e.g. 'Name 1: data cleaning, EDA, leakage audit; Name 2: modelling and MLflow; "
     "Name 3: explanations, app, report'")
h("Declaration of AI tool use", 2)
p("We used Claude (Anthropic) as a coding and writing assistant: to scaffold the data, training, explanation "
  "and app code, to suggest the leakage audit, and to draft parts of this report. All results come from running "
  "the code in our repository, and every number in this report is read from those outputs. Team members "
  "reviewed, ran and modified the code and are able to explain the implementation, the results and their "
  "limitations.")
todo("adjust this declaration to match exactly how your team used AI tools")

out = ROOT / "reports" / "Project2_Report.docx"
doc.save(out)
print("saved", out)
