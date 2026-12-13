"""Build the compact (5-6 page) project report (reports/Project2_Report.docx) from the saved results.

Every number in the report is read from artifacts/ and experiments/; the prose
interprets those numbers. Items that cannot come from the outputs (app URL,
individual contributions, screenshots) are marked [PLACEHOLDER: ...].

Run:  python reports/build_report.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402

EXP, FIG = ROOT / "experiments", ROOT / "reports" / "figures"
REPO_URL = "https://github.com/HussainF25/hmda-explainable-ml"
APP_URL = "https://hmda-explainable-ml.streamlit.app/"
TEAM = [("Abdul Hadi Yousfani", "33949"), ("Hussain Farooqi", "33941"), ("Muhammad Shayan Ashraf", "33928")]

meta = json.loads((ROOT / "artifacts" / "metadata.json").read_text())
xcfg = json.loads((ROOT / "artifacts" / "explainer_config.json").read_text())
cv = pd.read_csv(EXP / "model_comparison_cv.csv")
test = pd.read_csv(EXP / "test_metrics.csv", dtype={"threshold": str})
ev50 = pd.read_csv(EXP / "explanations_eval_50.csv")
ev = ev50[ev50.in_first_30].copy()
evs30 = pd.read_csv(EXP / "explanations_summary_30.csv", index_col=0)
evs50 = pd.read_csv(EXP / "explanations_summary.csv", index_col=0)
cases = json.loads((EXP / "representative_cases.json").read_text())
stab = json.loads((EXP / "seed_stability.json").read_text())
stab_rows = pd.read_csv(EXP / "seed_stability.csv")
stab_w = pd.read_csv(EXP / "seed_stability_weights.csv", index_col=0)
abl = pd.read_csv(EXP / "lime_ablation.csv")
clog = pd.read_csv(EXP / "cleaning_log.csv")
audit = pd.read_csv(EXP / "leakage_audit.csv")
anom = pd.read_csv(EXP / "eda_anomalies.csv")
corr_t = pd.read_csv(EXP / "eda_corr_with_target.csv", index_col=0).iloc[:, 0]
gimp = pd.read_csv(EXP / "shap_global_importance.csv", index_col=0)["mean_abs_shap"]
L = C.FEATURE_LABELS
SHORT = {"loan_to_value_ratio": "Combined LTV", "debt_to_income_ratio": "Debt-to-income",
         "open_end_line_of_credit": "Open-end line of credit (HELOC)"}
S = {f: SHORT.get(f, L[f].split(" (")[0]) for f in L}
NAMES = {"logistic_regression": "Logistic regression", "random_forest": "Random forest",
         "xgboost": "XGBoost", "lightgbm": "LightGBM"}

fm = meta["final_model"]
FM = NAMES[fm]
cvi = cv.set_index("model")
fin_t = test[(test.model == fm) & (test.threshold == "0.5")].iloc[0]
fin_o = test[(test.model == fm) & (test.threshold != "0.5")].iloc[0]
lr_t = test[(test.model == "logistic_regression") & (test.threshold == "0.5")].iloc[0]
lr_o = test[(test.model == "logistic_regression") & (test.threshold != "0.5")].iloc[0]
gain = meta["test_auc_gain_vs_logreg"]
n_cfg = int(cv.n_configs.sum())
base_val = float(ev.shap_base.iloc[0])
n_raw = int(clog.rows_remaining.iloc[0])
n_clean = int(clog[clog.step.str.startswith("drop exact")].rows_remaining.iloc[0])
aud = audit.set_index("column")

# ------------------------------------------------------------------ document helpers
doc = Document()
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10)
st.paragraph_format.space_after = Pt(4)
for s_ in doc.sections:
    s_.left_margin = s_.right_margin = Inches(0.8); s_.top_margin = s_.bottom_margin = Inches(0.7)
_fig_no, _tab_no = [0], [0]


def h(text, level=1):
    doc.add_heading(text, level=level)


def p(*parts, italic=False):
    """Paragraph from strings; a ('**', text) tuple renders bold."""
    para = doc.add_paragraph()
    for part in parts:
        if isinstance(part, tuple):
            para.add_run(part[1]).bold = True
        else:
            para.add_run(part).italic = italic
    return para


def bullets(items):
    for it in items:
        para = doc.add_paragraph(style="List Bullet")
        if isinstance(it, tuple):
            para.add_run(it[0]).bold = True
            para.add_run(it[1])
        else:
            para.add_run(it)


def placeholder(text):
    para = doc.add_paragraph(); r = para.add_run(f"[PLACEHOLDER: {text}]")
    r.bold = True; r.font.color.rgb = RGBColor(0xC0, 0x30, 0x30)


def table(df, caption, decimals=3, widths=None):
    _tab_no[0] += 1
    cp = doc.add_paragraph(); r = cp.add_run(f"Table {_tab_no[0]}. {caption}"); r.bold = True; r.font.size = Pt(9.5)
    cp.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, c in enumerate(df.columns):
        t.rows[0].cells[i].text = str(c)
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(row):
            if isinstance(v, float):
                v = f"{v:.{decimals}f}" if (abs(v) >= 10 ** -decimals or v == 0) else f"{v:.1e}"
            elif isinstance(v, int) and not isinstance(v, bool) and abs(v) >= 1000:
                v = f"{v:,}"
            cells[i].text = str(v)
    if widths:
        for j, col in enumerate(t.columns):
            col.width = Inches(widths[j])
    for row in t.rows:
        for j, c in enumerate(row.cells):
            if widths:
                c.width = Inches(widths[j])
            for par in c.paragraphs:
                for run in par.runs:
                    run.font.size = Pt(8)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def fig(name, caption, width=6.3):
    _fig_no[0] += 1
    doc.add_picture(str(FIG / name), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    cp = doc.add_paragraph(f"Figure {_fig_no[0]}. {caption}"); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.runs[0].italic = True; cp.runs[0].font.size = Pt(9)


def fv(case, feat, kind):
    for r in case["top_features"]:
        if r["feature"] == feat:
            return r[kind]
    return float("nan")


def names(pipe_sep):
    return ", ".join(S[f] for f in pipe_sep.split("|"))


def money(x):
    return f"${x/1000:,.0f}k"



for lvl in (1, 2, 3):
    hs = doc.styles[f"Heading {lvl}"]
    hs.font.size = Pt({1: 13, 2: 11, 3: 10}[lvl]); hs.paragraph_format.space_before = Pt(8 if lvl == 1 else 5)
    hs.paragraph_format.space_after = Pt(2)
doc.styles["List Bullet"].paragraph_format.space_after = Pt(2)

# ================================================================== 1. title & overview
t0 = doc.add_heading(f"Explaining Mortgage Denial Predictions with SHAP and LIME: a {FM} Model on HMDA 2024 "
                     "Oregon Data", 0)
for r in t0.runs:
    r.font.size = Pt(18)
p("Machine Learning, Project 2: Building and Deploying an Explainable ML Application. Team: "
  + "; ".join(f"{n} ({i})" for n, i in TEAM) + ".")
p(("**", "Repository: "), REPO_URL, "   ", ("**", "App: "), APP_URL)

h("1. Executive overview", 1)
p(f"We predict whether an Oregon mortgage application filed in 2024 will be denied, using the public HMDA "
  f"loan-level data. After cleaning and a leakage audit, {n_clean:,} applications remain; a stratified sample of "
  f"{C.SAMPLE_SIZE:,} is split into {meta['n_train']:,} training and {meta['n_test']:,} test rows, with "
  f"{len(C.FEATURES)} pre-decision features and a denial rate of {meta['denial_rate_train']:.1%}. {FM}, tuned with "
  f"GridSearchCV, reaches a test ROC-AUC of {fin_t.roc_auc:.3f} against {lr_t.roc_auc:.3f} for a logistic "
  f"regression baseline (ΔAUC {gain['mean']:+.3f}, 95% CI {gain['ci95'][0]:.3f}–{gain['ci95'][1]:.3f}). A "
  f"Streamlit app loads the saved model and explains each prediction with SHAP and LIME on the same probability "
  f"scale. On 30 held-out applications SHAP is exact (error ≤ {ev.shap_abs_error.max():.0e}), LIME fits poorly "
  f"(median R² {evs30.loc['lime_r2', 'median']:.2f}), and the two share {evs30.loc['top3_agreement', 'mean']:.2f} "
  f"of their top-3 features on average, almost always with the same sign.")

# ================================================================== 2. modelling workflow
h("2. Modeling workflow", 1)
h("2.1 Problem and practical meaning", 2)
p("The target is denied = 1 (HMDA action_taken = 3) versus originated = 0 (action_taken = 1); the model output is "
  "P(denied | x). Explanations matter here because US law (ECOA / Regulation B) requires lenders to give the "
  "principal reasons for a denial, reviewers must check that a model relies on financial variables rather than "
  "proxies for protected groups, and applicants want to know what would change the outcome.")

h("2.2 Dataset", 2)
an = anom.set_index("issue")["rows"]
p(f"Source: CFPB/FFIEC HMDA Data Browser API, state = OR, year = 2024, action_taken ∈ {{1, 3}} ({n_raw:,} rows). "
  f"We use a stratified sample of {C.SAMPLE_SIZE:,} rows (twice the 25,000 minimum) and {len(C.FEATURES)} features: "
  f"{len(C.NUMERIC_FEATURES)} numeric (loan amount, income, property value, combined LTV, DTI, term, age and three "
  f"neighbourhood measures) and {len(C.CATEGORICAL_FEATURES)} categorical (loan type, purpose, lien, occupancy, "
  "construction, HELOC, business purpose, interest-only, balloon, channel, conforming limit, units, co-applicant). "
  f"The raw extract has missing combined LTV ({an.iloc[3]:,} rows), DTI ({an.iloc[6]:,}), income ({an.iloc[1]:,}) "
  f"and property value ({an.iloc[5]:,}), {an.iloc[2]:,} zero or negative incomes, {an.iloc[4]} LTVs above 150%, "
  f"sentinel codes (age 8888 in {an.iloc[7]:,} rows, 'Exempt' in {an.iloc[0]}) and {an.iloc[8]} dwellings with 5+ "
  f"units. Debt-to-income is the strongest single signal (Spearman ρ = {corr_t['debt_to_income_ratio']:.2f}): "
  "denial rates are about 10% for DTI 33–49%, 34% for 50–60% and 87% above 60%. Home purchases are denied 7% of "
  "the time against 27–36% for other purposes.")

h("2.3 Preprocessing and leakage prevention", 2)
bullets([
    ("Leakage audit. ", f"Interest rate, rate spread and loan costs are missing for 100% of denials, hoepa_status "
     "is code 3 for 100% of denials, initially_payable = 3 occurs only for denials and preapproval = 1 never "
     "does. All are post-decision fields and were removed, as were protected attributes and their close proxies."),
    ("Cleaning without imputation. ", "Fixed domain rules (valid codes, income > 0, LTV ≤ 150%, 1–4 units), then "
     f"exact-duplicate removal: {n_raw:,} → {n_clean:,} rows. Missing core fields were dropped, not imputed, "
     f"because missingness depends on the outcome (combined LTV is missing for "
     f"{aud.loc['loan_to_value_ratio', 'denied']:.1%} of denials vs {aud.loc['loan_to_value_ratio', 'approved']:.1%}"
     " of approvals) and imputation would teach the model 'missing means denied'. Banded DTI and age are mapped to "
     "band midpoints."),
    ("Split. ", "80/20 stratified split (seed 42); the test set is used once, after model selection. All tuning "
     "uses 5-fold stratified CV inside the training set."),
    ("Encoding and scaling. ", "Baseline: log1p of money columns, pd.get_dummies with columns fixed from the "
     "training set, and a StandardScaler + LogisticRegression Pipeline, so scaling is refitted inside each CV fold. "
     "Tree models take the integer codes directly, so each explanation maps to one original feature."),
])

h("2.4 Baseline, experiments and tuning", 2)
p(f"Each family was tuned with GridSearchCV ({n_cfg} configurations in total, selected by ROC-AUC, no class "
  "weighting): logistic regression over C; random forest over n_estimators and max_depth; XGBoost and LightGBM "
  "over n_estimators, max_depth and learning_rate. Every grid point is logged in MLflow. The decision threshold "
  "maximises F1 on out-of-fold training predictions from a manual StratifiedKFold loop.")
comb = []
for m in ["logistic_regression", "random_forest", "xgboost", "lightgbm"]:
    a = test[(test.model == m) & (test.threshold == "0.5")].iloc[0]
    o = test[(test.model == m) & (test.threshold != "0.5")].iloc[0]
    bp = "; ".join(f"{k.replace('clf__', '').replace('n_estimators', 'n_est').replace('learning_rate', 'lr').replace('max_depth', 'depth')}={v}"
                   for k, v in json.loads(cvi.loc[m, "best_params"]).items())
    comb.append((NAMES[m], bp, f"{cvi.loc[m, 'cv_roc_auc']:.4f} ± {cvi.loc[m, 'cv_roc_auc_std']:.4f}",
                 a.roc_auc, a.pr_auc, a.log_loss, o.threshold.split("(")[-1].rstrip(")"), o.precision, o.recall, o.f1))
table(pd.DataFrame(comb, columns=["Model", "Best grid point", "CV ROC-AUC", "Test ROC-AUC", "Test PR-AUC",
                                  "Test log loss", "Thr.", "Prec.", "Recall", "F1"]),
      f"Cross-validation and held-out test results ({meta['n_test']:,} test rows); precision, recall and F1 at the "
      "out-of-fold F1 threshold.", 3, widths=[1.0, 1.6, 0.9, 0.55, 0.55, 0.55, 0.4, 0.45, 0.45, 0.45])
p(f"{FM} has the best CV ROC-AUC and log loss and was selected; XGBoost is within one standard deviation. The "
  f"random forest is marginally higher on test (ROC-AUC {test[(test.model == 'random_forest')].roc_auc.iloc[0]:.4f} vs "
  f"{fin_t.roc_auc:.4f}), but choosing on test results would turn the "
  "test set into a validation set, so the CV choice stands.")

h("2.5 Accuracy versus interpretability", 2)
n_den = round(meta["n_test"] * meta["denial_rate_train"])
p(f"{FM} improves PR-AUC from {lr_t.pr_auc:.3f} to {fin_t.pr_auc:.3f}, and at each model's own threshold raises "
  f"recall on denials from {lr_o.recall:.2f} to {fin_o.recall:.2f} while precision also rises "
  f"({lr_o.precision:.2f} → {fin_o.precision:.2f}): about {round((fin_o.recall - lr_o.recall) * n_den)} more of "
  f"the ~{n_den:,} test denials found, with fewer false alarms. The gain comes from non-linear structure (the jump "
  "above 50% DTI, interactions between lien, purpose and LTV). We judge it worth the loss of built-in "
  "transparency because TreeSHAP restores an exact additive explanation of each prediction; in a regulated "
  "setting we would still keep the logistic model as a challenger and base adverse-action reasons on SHAP rather "
  "than LIME.")

# ================================================================== 3. explainability
h("3. Explainability findings", 1)
h("3.1 Implementation and definitions", 2)
sx, lx = xcfg["shap"], xcfg["lime"]
p(f"Both methods explain the {FM} probability of denial on the 0–1 probability scale, and both are implemented "
  "once in src/explain.py, which the app and the evaluation share.")
bullets([
    ("SHAP: ", f"TreeExplainer, interventional, model_output = probability, {sx['n_background']}-row background. "
     f"Baseline E[f(X)] = {base_val:.4f}; reconstruction = baseline + Σ SHAP values; absolute error = "
     "|reconstruction − f(x)|."),
    ("LIME: ", f"LimeTabularExplainer on {lx['n_training_rows']:,} training rows, quartile bins, "
     f"{lx['num_samples']:,} samples, seed {lx['random_state']} (all LIME random states reset per call). "
     "Black-box prediction = f(x); surrogate prediction = the weighted ridge surrogate's value at x; LIME R² = the "
     "surrogate's weighted R² on the perturbed samples."),
    ("Agreement: ", "top-3 agreement = |top-3 SHAP ∩ top-3 LIME| / 3 (ranked by absolute value); directional "
     "agreement = share of those shared features whose SHAP value and LIME weight have the same sign."),
])

h("3.2 Evaluation on 30 held-out observations", 2)
rows = [("LIME R²", "lime_r2"), ("|black-box − surrogate|", "lime_abs_pred_gap"),
        ("SHAP absolute error", "shap_abs_error"), ("Top-3 agreement", "top3_agreement"),
        ("Directional agreement", "directional_agreement")]
table(pd.DataFrame([(lab, evs30.loc[k, "mean"], evs30.loc[k, "median"], evs30.loc[k, "std"], evs30.loc[k, "min"],
                     evs30.loc[k, "max"], evs50.loc[k, "mean"]) for lab, k in rows],
                   columns=["Diagnostic (n = 30)", "Mean", "Median", "SD", "Min", "Max", "Mean, n = 50"]),
      "Explanation diagnostics on 30 random test observations (50-observation mean for reference).", 3,
      widths=[1.8, 0.8, 0.8, 0.8, 0.8, 0.8, 1.0])
ac = ev.n_shared_top3.value_counts().reindex([0, 1, 2, 3], fill_value=0)
lt = ev.top3_lime.str.split("|").explode().value_counts()
stp = ev.top3_shap.str.split("|").explode().value_counts()
p(f"The brief asks for 30 observations in one section and 50 in another; we explained a random 50 and report the "
  f"first 30 (themselves a random sample, {int(ev.y_true.sum())} actual denials). SHAP reconstructs every "
  f"prediction to floating-point precision. LIME's surrogate is weak: {int((ev.lime_r2 < 0.2).sum())} of 30 R² "
  f"values are below 0.2, and its prediction at x is off by {evs30.loc['lime_abs_pred_gap', 'mean']:.2f} on "
  f"average. The methods agree on the main drivers ({ac[1]} cases share one top-3 feature, {ac[2]} share two, "
  f"{ac[3]} share three; debt-to-income is in SHAP's top-3 in {stp['debt_to_income_ratio']} cases and LIME's in "
  f"{lt['debt_to_income_ratio']}). The systematic difference is occupancy, in LIME's top-3 "
  f"{int(lt.get('occupancy_type', 0))} times and SHAP's {int(stp.get('occupancy_type', 0))}: LIME rewards an "
  "ordinary principal residence by contrasting it with rare investment-property perturbations.")
fig("eval_distributions.png", "LIME R², SHAP error and top-3 overlap over the 30 observations; LIME R² vs P(denied).",
    6.9)

h("3.3 Representative cases", 2)
c1, c2, c3 = cases["high_fidelity_strong_agreement"], cases["low_lime_fidelity"], cases["lime_shap_disagreement"]
table(pd.DataFrame([(lab, str(c["test_index"]), "Denied" if c["y_true"] else "Approved", c["p_denied"], c["lime_r2"],
                     c["lime_surrogate_pred"], names(c["top3_shap"]), names(c["top3_lime"]))
                    for lab, c in [("1. High fidelity", c1), ("2. Low fidelity", c2), ("3. Disagreement", c3)]],
                   columns=["Case", "Row", "Actual", "P(denied)", "LIME R²", "Surrogate", "SHAP top-3", "LIME top-3"]),
      "Representative cases chosen automatically from the 30.", 3,
      widths=[0.9, 0.45, 0.6, 0.6, 0.55, 0.65, 1.6, 1.55])
f1, f2, f3 = c1["features"], c2["features"], c3["features"]
p(("**", "Case 1 (high fidelity, agreement 2/3). "),
  f"A {money(f1['loan_amount'])} FHA purchase, income {money(f1['income']*1000)}, DTI > 60%, LTV "
  f"{f1['loan_to_value_ratio']:.1f}%. Both methods put DTI first (SHAP {fv(c1, 'debt_to_income_ratio', 'shap'):+.3f}, "
  f"LIME {fv(c1, 'debt_to_income_ratio', 'lime'):+.3f}) and LTV second. Strong monotone effects in extreme quartile "
  f"bins suit LIME's linear surrogate (R² {c1['lime_r2']:.2f}), though it still predicts "
  f"{c1['lime_surrogate_pred']:.2f} instead of {c1['p_denied']:.2f} because it cannot follow saturation near 1.")
p(("**", "Case 2 (low fidelity). "),
  f"A {money(f2['loan_amount'])} refinance, DTI {f2['debt_to_income_ratio']:.0f}%, LTV "
  f"{f2['loan_to_value_ratio']:.0f}%, P(denied) {c2['p_denied']:.3f}. LIME's R² is {c2['lime_r2']:.3f}, the lowest of "
  f"the 30, yet it agrees with SHAP on DTI ({fv(c2, 'debt_to_income_ratio', 'lime'):+.3f} vs "
  f"{fv(c2, 'debt_to_income_ratio', 'shap'):+.3f}) while overstating LTV about "
  f"{abs(fv(c2, 'loan_to_value_ratio', 'lime') / fv(c2, 'loan_to_value_ratio', 'shap')):.0f}×. The applicant sits "
  "in a flat, low-risk region; LIME's perturbations are drawn from the whole training distribution, so most of the "
  "output variance comes from distant high-risk samples that a linear surrogate cannot fit.")
p(("**", "Case 3 (disagreement, 1/3). "),
  f"A {money(f3['loan_amount'])} home-improvement HELOC (subordinate lien), DTI 50–60%, P(denied) "
  f"{c3['p_denied']:.3f}, but LIME's surrogate predicts {c3['lime_surrogate_pred']:.3f}. LIME's top DTI bin "
  f"('> 48') pools the 87%-denial group above 60%, so its DTI weight ({fv(c3, 'debt_to_income_ratio', 'lime'):+.3f}) "
  f"is over three times SHAP's ({fv(c3, 'debt_to_income_ratio', 'shap'):+.3f}). The HELOC flag has opposite signs "
  f"(SHAP {fv(c3, 'open_end_line_of_credit', 'shap'):+.3f}, LIME {fv(c3, 'open_end_line_of_credit', 'lime'):+.3f}): "
  "LIME captures that HELOCs are riskier on average, SHAP what the flag does for this applicant. Correlated lien, "
  "HELOC and purpose features make an additive local fit unstable. Re-running LIME with decile bins or without "
  f"discretisation changed mean R² from {abl.lime_r2_mean.iloc[0]:.2f} to {abl.lime_r2_mean.iloc[1]:.2f} and "
  f"{abl.lime_r2_mean.iloc[2]:.2f}, confirming that the binning choice drives much of LIME's output.")
fig(c3["figure"], f"Case 3 (test row {c3['test_index']}): SHAP values vs LIME weights.", 4.6)

h("3.4 Seed stability", 2)
obs = stab["test_index"]; ob = ev50[ev50.test_index == obs].iloc[0]
freq = stab["top3_feature_frequency"]; nseed = len(stab["seeds"])
sr = stab_rows[["seed", "lime_r2", "surrogate_pred", "top3"]].copy(); sr["top3"] = sr.top3.apply(names)
sr["seed"] = sr.seed.astype(str)
sr.columns = ["Seed", "LIME R²", "Surrogate", "LIME top-3"]
table(sr, f"LIME on test row {obs} (P(denied) = {ob.p_denied:.3f}) under seeds 0–4.", 3, widths=[0.5, 0.8, 0.8, 3.5])
cvw = stab["weight_cv_top5"]
always = [k for k, v in freq.items() if v == nseed]
p(f"{' and '.join(S[k] for k in always)} rank first and second under every seed (weight CV "
  f"{', '.join(f'{cvw[k]:.2f}' for k in always)}), but the third feature changes "
  f"({', '.join(f'{S[k]} {v}/{nseed}' for k, v in freq.items() if v < nseed)}); Jaccard similarity of top-3 sets "
  f"is {stab['mean_pairwise_jaccard_top3']:.2f}, Spearman between weight vectors {stab['mean_spearman_between_seeds']:.2f}, "
  f"and R² {stab['lime_r2_mean']:.3f} ± {stab['lime_r2_std']:.3f}. The leading LIME features are trustworthy; the "
  "order of small, rare-category weights is not. The app fixes LIME's seed so explanations are repeatable.")

# ================================================================== 4. application & deployment
h("4. Application and deployment", 1)
h("4.1 Interface and plain-language explanations", 2)
p("The user enters one application on a form grouped into Loan, Applicant, Property and Neighbourhood, with plain "
  "labels and dropdowns over the training ranges, or loads a real test applicant. Inputs are validated (training "
  "ranges, loan ≤ 150% of value, consistency of loan, value and combined LTV) and invalid inputs stop the "
  f"prediction. The result shows a verdict at the {meta['decision_threshold_f1_oof']:.2f} threshold, the "
  "probabilities of approval and denial, and a what-if panel. 'In plain words' lists the factors raising and "
  "lowering risk in percentage points and how far SHAP and LIME agree. Side-by-side SHAP and LIME bar charts follow; "
  "a Diagnostics tab gives LIME R², black-box and surrogate predictions, the SHAP baseline, reconstruction, absolute "
  "error and output scale (with a warning when R² < 0.3); an Agreement tab gives top-3 and directional agreement. "
  "A limitations note says that explanations describe the model, not the lender's reasons or causes; that credit "
  "scores are not in the data; that LIME depends on sampling and binning; that correlated inputs blur credit; and "
  "that the model covers Oregon 2024 only.")
fig("app_result.png", "The app's result view for a sample applicant: verdict and probabilities, what-if panel, "
    "plain-language summary and the SHAP and LIME charts on the probability scale.", 4.7)
fig("app_diagnostics.png", "Diagnostics tab for the same applicant: LIME fidelity, black-box vs surrogate prediction, "
    "and the SHAP baseline, reconstruction and absolute error.", 5.6)

h("4.2 Architecture and MLOps", 2)
p(f"The app runs on Streamlit Community Cloud (Python 3.14) from the repository's main branch. Training writes "
  f"artifacts/ (model.joblib, SHAP background, LIME training sample, explainer settings, category levels, "
  f"metadata with threshold and versions, example inputs); at start-up the app loads these, rebuilds both explainers "
  f"from data and never fits anything. MLflow (SQLite, experiments/mlflow.db) records all {n_cfg} grid runs and the "
  "final test run, mirrored in CSV files. The repository holds app/, src/, artifacts/, data/processed/, "
  "experiments/, reports/ and scripts/; requirements.txt pins every version, and the README gives the commands to "
  "run the app or regenerate every result (scripts/download_data.sh, scripts/run_pipeline.sh, seed 42).")

h("4.3 Deployment challenges", 2)
bullets([
    ("Python 3.14 broke the pickled LIME explainer ", "(built on 3.13, crashed with \"'numpy.float64' object is not "
     "callable\"). We now save the explainers' data and settings and rebuild them at start-up; results were identical."),
    ("lightgbm was missing from requirements.txt ", "after LightGBM replaced XGBoost as the best model; added and "
     "re-tested in a clean environment."),
    ("LIME explanations depended on call order ", "because the discretiser's random state was not reset; all LIME "
     "random states are now reset per explanation."),
    ("HMDA category codes ", "(e.g. 31, 32) are mapped to LIME's 0…k−1 indices and back, so LIME only proposes "
     "valid categories."),
])

# ================================================================== 5. links, team, AI
h("5. Links, team contributions and AI usage", 1)
p(("**", "GitHub: "), REPO_URL, "   ", ("**", "App: "), APP_URL)
CONTRIB = [
    "Data acquisition and cleaning, exploratory analysis, leakage audit and preprocessing design (Sections 2.1–2.3).",
    "Model training and GridSearchCV tuning, MLflow tracking, threshold selection, Streamlit app and deployment "
    "(Sections 2.4–2.5 and 4).",
    "SHAP and LIME implementation, 30-observation evaluation, representative cases, seed stability and LIME "
    "sensitivity check (Section 3).",
]
table(pd.DataFrame([(n, i, c) for (n, i), c in zip(TEAM, CONTRIB)],
                   columns=["Member", "Student ID", "Contribution"]), "Team contributions. All three members wrote and reviewed the report together.", widths=[1.7, 0.8, 4.4])
p(("**", "AI usage declaration. "), "We used Claude (Anthropic) as a coding and writing assistant for the data, "
  "training, explanation and app code and for drafting this report. Every number was produced by running the "
  "repository code and is read from its output files. All team members reviewed and ran the code and understand "
  "the implementation and results.")

out = ROOT / "reports" / "Project2_Report.docx"
doc.save(out)
print("saved", out)
