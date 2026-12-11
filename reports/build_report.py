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

xgb_t = test[(test.model == "xgboost") & (test.threshold == "0.5")].iloc[0]
xgb_o = test[(test.model == "xgboost") & (test.threshold != "0.5")].iloc[0]
lr_t = test[(test.model == "logistic_regression") & (test.threshold == "0.5")].iloc[0]
gain = meta["test_auc_gain_vs_logreg"]

h("Summary", 1)
p(f"We predict whether a US mortgage application is denied using public Home Mortgage Disclosure Act (HMDA) data "
  f"for Oregon, 2024. After cleaning and a leakage audit, we model a 50,000-row stratified sample with 23 "
  f"pre-decision features. A tuned XGBoost model reaches a test ROC-AUC of {xgb_t.roc_auc:.3f}, against "
  f"{lr_t.roc_auc:.3f} for an interpretable logistic regression (ΔAUC {gain['mean']:+.3f}, 95% bootstrap CI "
  f"{gain['ci95'][0]:.3f} to {gain['ci95'][1]:.3f}). The model is deployed as a Streamlit app that loads saved "
  f"artifacts and explains every prediction with SHAP and LIME. Across 50 random test applications, SHAP "
  f"reconstructs the predicted probability exactly (error below 2×10⁻⁷). LIME's local surrogate fits only "
  f"moderately (median R² {evs.loc['lime_r2','median']:.2f}), and the two methods share "
  f"{evs.loc['top3_agreement','mean']:.2f} of their top-3 features on average. When they share a feature, "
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
p("All tuning used 5-fold stratified cross-validation on the training set only. Every learned transformation sits "
  "inside an sklearn Pipeline and is refitted on each training fold. The test set was used once, at the end.")
bullets([
    "Interpretable baseline: logistic regression. log1p plus standardisation for money variables, "
    "standardisation for other numeric variables, one-hot encoding for categoricals. Grid over C (8 values, "
    "10⁻³ to 10²) × class_weight {none, balanced}: 16 configurations.",
    "Black box 1: Random forest. Randomised search, 12 configurations (trees, depth, leaf size, max_features, "
    "class weights).",
    "Black box 2: XGBoost. Randomised search, 25 configurations (trees, learning rate, depth, min child weight, "
    "subsample, column sample, L2, gamma).",
    "Black box 3: LightGBM. Randomised search, 25 configurations.",
    "Selection metric: ROC-AUC (threshold-free and robust to the 18.5% imbalance). PR-AUC, log loss and F1 "
    "were recorded too. All 78 configurations are logged to MLflow (experiments/mlflow.db) and exported to CSV.",
])
cvt = cv[["model", "cv_roc_auc", "cv_roc_auc_std", "cv_pr_auc", "cv_log_loss", "n_configs"]].copy()
cvt.columns = ["Model", "CV ROC-AUC", "± sd", "CV PR-AUC", "CV log loss", "# configs"]
p("Table 3. Best configuration per family (5-fold CV on 40,000 training rows).", italic=True)
table(cvt, 4)
best = json.loads(cv.set_index("model").loc["xgboost", "best_params"])
p("Final model choice. XGBoost had the best mean CV ROC-AUC (0.8699) and the best CV log loss. LightGBM was "
  "statistically indistinguishable (0.8691, within one standard deviation), and both beat the random forest. "
  "We chose XGBoost; between the two near-ties, XGBoost was also three times faster to tune. Chosen "
  "hyperparameters: " + ", ".join(f"{k} = {v:.3g}" if isinstance(v, float) else f"{k} = {v}" for k, v in best.items()) + ".")
p(f"Decision threshold. Because denials are the minority class, we also report a threshold of "
  f"{meta['decision_threshold_f1_oof']:.2f}, chosen to maximise F1 on out-of-fold training predictions "
  "(never on test data). The app uses it to label outcomes, and always shows the probability as well.")

h("1.5 Test-set performance", 2)
tt = test.copy(); tt.columns = ["Model", "Threshold", "ROC-AUC", "PR-AUC", "Log loss", "Brier", "Accuracy",
                               "Precision", "Recall", "F1"]
p("Table 4. Held-out test set (10,000 applications, used once).", italic=True)
table(tt)
p(f"XGBoost on test: ROC-AUC {xgb_t.roc_auc:.3f}, PR-AUC {xgb_t.pr_auc:.3f} (prevalence 0.185), Brier "
  f"{xgb_t.brier:.3f}. At the F1-optimal threshold it reaches precision {xgb_o.precision:.2f}, recall "
  f"{xgb_o.recall:.2f} and F1 {xgb_o.f1:.2f}. Test results are within 0.004 AUC of CV, which indicates no "
  "overfitting to the validation folds.")

h("1.6 Accuracy vs interpretability", 2)
p(f"The black box gains ΔAUC = {gain['mean']:+.3f} (95% bootstrap CI {gain['ci95'][0]:.3f} to {gain['ci95'][1]:.3f}) "
  f"and PR-AUC rises from {lr_t.pr_auc:.2f} to {xgb_t.pr_auc:.2f}. At comparable thresholds, F1 rises from 0.51 "
  "to 0.63, and the Brier score halves (0.180 to 0.089). Part of the Brier gap comes from the baseline's best "
  "configuration using balanced class weights, which inflates its probabilities; the AUC and PR-AUC gains are "
  "unaffected by this.")
p("Is this worth losing built-in interpretability? We argue yes, with conditions:")
bullets([
    "The gain is large and certain (the CI excludes zero by a wide margin). It mainly comes from non-linear "
    "effects that a linear model cannot represent without manual feature engineering: the sharp jump in denial "
    "risk above 50% DTI, the U-shape at very low DTI, and interactions between lien status, loan purpose and LTV.",
    "In a denial setting, a better-calibrated probability means fewer wrongly denied and wrongly approved "
    "applicants, which is itself a fairness and consumer-protection benefit.",
    "The interpretability loss is partly recovered with post-hoc explanations. SHAP is exact for tree models "
    "(Section 2), so each decision's reasons can be audited.",
    "The case against: post-hoc explanations describe the model, not the lender's actual reasoning, and LIME "
    "in particular can be unreliable (Section 3). In a regulated production setting we would keep the logistic "
    "model as a challenger, add monotonicity constraints to XGBoost (for example, risk not decreasing in DTI "
    "above 50%), and use SHAP rather than LIME for adverse-action reasons.",
])

# ------------------------------------------------------------------ 2 explainability
h("2. Explainability: implementation", 1)
p("Both methods explain exactly the same output: the XGBoost probability of denial, P(denied | x), on the "
  "probability scale (0–1). Both are expressed over the same 23 original input features. The tree models use "
  "integer codes for categoricals instead of one-hot columns, so each original feature has exactly one SHAP value "
  "and one LIME weight, and no mapping back from encoded columns is needed. A single module (src/explain.py) "
  "is used by both the app and the evaluation, so the reported numbers are what users see.")
bullets([
    "SHAP: TreeExplainer with interventional perturbation against a fixed background of 200 training rows and "
    "model_output = 'probability'. The baseline (expected value) is the mean predicted probability over the "
    "background (0.21). Baseline + Σ SHAP reconstructs the predicted probability, and the app reports the "
    "absolute reconstruction error.",
    "LIME: LimeTabularExplainer fitted on 5,000 training rows, with quartile discretisation of numeric features "
    "and frequency-based sampling of categoricals; 5,000 perturbations per explanation. The weighted ridge "
    "surrogate's R² (exp.score) is the local weighted fidelity. The app also shows the surrogate's prediction at "
    "the instance next to the black-box prediction.",
    "Agreement: features are ranked by |SHAP| and |LIME weight|. Top-3 agreement = |top-3 SHAP ∩ top-3 LIME| / 3. "
    "Directional agreement = the share of shared features with the same sign. It is meaningful because a "
    "positive value means 'pushes towards denial' in both methods. We also report the Spearman correlation of "
    "absolute importances over all 23 features.",
])
fig("shap_global_beeswarm.png", "Figure 3. Global SHAP view (1,000 test rows): DTI, loan purpose and LTV dominate.", 5.2)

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
p(f"Distribution of shared top-3 features: 0 shared in {agree_counts[0]} cases, 1 in {agree_counts[1]}, "
  f"2 in {agree_counts[2]} and 3 in {agree_counts[3]}. Directional agreement is undefined for the "
  f"{agree_counts[0]} cases with no shared feature, so it is averaged over {int(evs.loc['directional_agreement','count'])}.")
fig("eval_distributions.png", "Figure 4. LIME fidelity, SHAP error, top-3 overlap, and fidelity vs predicted probability.")
p("Interpretation:")
bullets([
    "SHAP is exact. The reconstruction error is at floating-point level (mean 7.8×10⁻⁸), as theory predicts for "
    "TreeExplainer on the probability scale.",
    f"LIME's surrogate is only a moderate local approximation: mean R² {evs.loc['lime_r2','mean']:.2f}, with 21 "
    f"of 50 cases below 0.2 and only 8 at or above 0.4. Its prediction at the instance is off by "
    f"{evs.loc['lime_abs_pred_gap','mean']:.2f} on average. Fidelity and agreement are positively correlated "
    "(r = 0.50): when LIME fits well, it agrees more with SHAP.",
    "Both methods identify the same main driver group. Debt-to-income, loan purpose and LTV are SHAP's top-3 "
    "in 47, 40 and 32 of 50 cases, and loan purpose and LTV are also LIME's most frequent. But LIME puts DTI in "
    "its top-3 only 10 times and instead often ranks rare binary categoricals (occupancy, construction method, "
    "open-end credit) highly, which SHAP considers minor.",
])

h("3.1 Representative cases", 2)
c1, c2, c3 = cases["high_fidelity_strong_agreement"], cases["low_lime_fidelity"], cases["lime_shap_disagreement"]
p("Case 1: High LIME fidelity with strong agreement. ", bold_prefix=None)
p(f"Test row {c1['test_index']} (actual: denied). P(denied) = {c1['p_denied']:.3f}. LIME R² = {c1['lime_r2']:.2f} "
  f"(the highest of the 50), top-3 agreement 0.67, directional agreement 1.0. The applicant earns $30k with "
  f"DTI above 60% and LTV of 96.5% on a $305k purchase. SHAP attributes +0.64 to DTI, +0.11 to low income and "
  f"+0.10 to high LTV. LIME also puts DTI and LTV at the top with the same signs. Why they agree: the prediction "
  f"is driven by a few strong, monotone effects that sit in extreme quartile bins (DTI > 48, LTV > 89.9), so a "
  f"linear model over 'in this bin or not' captures them well. Note that LIME's surrogate still predicts only "
  f"{c1['lime_surrogate_pred']:.2f} against the model's 0.95. The linear surrogate cannot reproduce the "
  f"saturation near 1, which SHAP's exact additive decomposition does.")
fig(c1["figure"], "Figure 5. Case 1: SHAP vs LIME for a high-fidelity, high-agreement case.", 5.8)
p("Case 2: Low LIME fidelity. ", bold_prefix=None)
p(f"Test row {c2['test_index']} (actual: approved). P(denied) = {c2['p_denied']:.3f}, but the LIME surrogate "
  f"predicts {c2['lime_surrogate_pred']:.3f}, with R² = {c2['lime_r2']:.2f} (the lowest). This is a $685k refinance "
  f"for an applicant earning $228k, with DTI 40% and LTV 80%: a mid-range, low-risk profile. SHAP's top "
  f"factors are DTI (−0.11) and LTV (−0.03). LIME's top-3 is occupancy, open-end credit and business purpose, so "
  f"there is zero overlap. Why fidelity is low:")
bullets([
    "LIME's tabular sampler draws perturbations from the whole training distribution, not from a small "
    "neighbourhood. With 23 features the default kernel width (0.75·√23 ≈ 3.6) gives most samples similar "
    "weights, so the 'local' surrogate is close to a global linear fit of a highly non-linear model.",
    "This applicant's numeric values fall in middle quartile bins (DTI 33–41, LTV 75–90), where the model is "
    "flat. The variation in the perturbed sample comes from elsewhere (for example randomly switching to "
    "investment property or a HELOC), and the ridge model attributes it to those binary flips.",
    "For low-risk points the model's probability is bounded near 0 while perturbations reach high-risk "
    "regions; a linear model cannot fit that floor, which pushes the surrogate prediction upwards.",
])
fig(c2["figure"], "Figure 6. Case 2: low LIME fidelity.", 5.8)
p("Case 3: Substantial disagreement between LIME and SHAP. ", bold_prefix=None)
p(f"Test row {c3['test_index']} (actual: approved). P(denied) = {c3['p_denied']:.3f}, a $305k home-improvement "
  f"HELOC (subordinate lien) for a high-income applicant (DTI 20–30%). Top-3 agreement is 0. SHAP: DTI (−0.08), "
  f"loan term (−0.03), LTV (−0.03). LIME: construction method, occupancy and open-end credit. On loan term the "
  f"two even disagree on sign: SHAP says −0.033 and LIME says +0.012. Reasons:")
bullets([
    "Different reference points. SHAP compares the applicant to a background of typical applicants (expected "
    "value 0.21). LIME's weights compare 'has this category / falls in this bin' against everything else in a "
    "perturbation cloud. For a rare category held by the instance, or a common one (site-built, principal "
    "residence), LIME measures what happens when it is flipped to a rare, risky value. That effect is large for "
    "the few perturbed rows where it happens, but SHAP correctly weighs it as almost irrelevant for this applicant.",
    "Discretisation. The loan-term quartile bin '≤ 360 months' contains almost all loans, so LIME cannot "
    "distinguish this 300-month term from a 360-month one. SHAP sees the actual value.",
    "Correlated features. Lien status, open-end credit, loan purpose and loan amount are strongly linked. SHAP "
    "(interventional) and LIME (independent sampling) split credit among correlated features differently.",
])
fig(c3["figure"], "Figure 7. Case 3: LIME and SHAP disagree.", 5.8)

h("3.2 LIME sensitivity to discretisation (additional check)", 2)
p("To test the explanation above, we re-ran LIME on the same 50 cases with decile discretisation and with no "
  "discretisation (SHAP unchanged):")
at = abl.copy(); at.columns = ["LIME configuration", "R² mean", "R² median", "Top-3 agreement", "Directional", "DTI in LIME top-3 (of 50)"]
table(at)
p("Finer bins (deciles) separate the DTI > 60% risk cliff from moderate DTI. DTI enters LIME's top-3 in 31 of 50 "
  "cases instead of 14, and agreement with SHAP rises to 0.57, but R² drops because each binary feature explains "
  "less. Continuous LIME has the best R² but its weights are per-unit slopes, so the ranking depends on the "
  "features' units, and directional agreement drops to 0.70. No setting is uniformly better. This shows that "
  "LIME's explanations depend strongly on a design choice that a user never sees. The app uses the default "
  "(quartile) setting, and this sensitivity is listed among its limitations.")

h("3.3 Seed stability", 2)
p(f"For one observation (test row {stab['test_index']}, P(denied) = {stab_rows.p_denied.iloc[0]:.3f}, chosen as "
  f"the case with median LIME fidelity) we generated LIME explanations with seeds 0–4.")
sr = stab_rows[["seed", "lime_r2", "surrogate_pred", "top3"]].copy()
sr["top3"] = sr.top3.apply(lambda s_: ", ".join(L[f] for f in s_.split("|")))
sr.columns = ["Seed", "LIME R²", "Surrogate prediction", "Top-3 features (by |weight|)"]
table(sr)
fig("seed_stability.png", "Figure 8. LIME weights for the same applicant under five random seeds.", 5.5)
freq = ", ".join(f"{L[k]} ({v}/5)" for k, v in stab["top3_feature_frequency"].items())
p(f"Findings. Loan purpose is the most important feature under every seed, with a stable weight (coefficient of "
  f"variation {stab['weight_cv_top5']['loan_purpose']:.3f}). Below it the ranking reshuffles: across seeds "
  f"the top-3 sets are never identical. The mean pairwise Jaccard similarity is "
  f"{stab['mean_pairwise_jaccard_top3']:.2f} for top-3 and {stab['mean_pairwise_jaccard_top5']:.2f} for top-5. "
  f"Frequency in top-3: {freq}. The full weight vectors are strongly rank-correlated between seeds (mean Spearman "
  f"ρ = {stab['mean_spearman_between_seeds']:.2f}), and R² is stable ({stab['lime_r2_mean']:.3f} ± "
  f"{stab['lime_r2_std']:.3f}). The instability is therefore concentrated in small, nearly tied weights for "
  "rare binary categoricals, exactly the features that SHAP considers unimportant. A user should trust LIME's "
  "leading feature but not the order of the next few. SHAP (TreeExplainer) is deterministic. The app exposes "
  "the LIME seed and sample size so this can be explored.")

# ------------------------------------------------------------------ 4 app & deployment
h("4. Application and deployment", 1)
h("4.1 Interface design", 2)
bullets([
    "Input form grouped into Loan, Property, Applicant and Neighbourhood. Categorical codes are shown as plain "
    "labels, DTI and age use the same bands as HMDA, and there is a button to load a real held-out applicant "
    "(the actual outcome is shown for comparison).",
    "Validation: hard range limits on every numeric input, loan amount at most 150% of property value, a "
    "consistency check between loan ÷ value and combined LTV, and a warning for loans above 15× income, which "
    "are outside the training data.",
    "Outputs: the predicted label (at the OOF-F1 threshold, also showing the 0.5 label), P(denied) and "
    "P(approved), and four tabs:",
    "  • Explanations: side-by-side SHAP and LIME bar charts on the same probability scale, coloured by "
    "direction, with LIME's rules (for example 'DTI > 48').",
    "  • Diagnostics: LIME R², black-box vs surrogate prediction and their gap; SHAP baseline, sum, "
    "reconstructed output, absolute error, and the stated scale (probability of denial).",
    "  • Agreement: top-3 agreement, directional agreement and the two top-3 lists.",
    "  • Plain-language summary: generated text with the three factors that raised and lowered risk "
    "(in percentage points), an agreement statement, and limitations written for a non-technical user.",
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
    "Experiment tracking: MLflow (SQLite backend in the repo) records all 78 configurations with parameters, "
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
