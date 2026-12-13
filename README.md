# Explainable mortgage-denial prediction (HMDA 2024, Oregon)

An end-to-end ML project that predicts whether a US mortgage application is **denied**, and explains each prediction with **SHAP** and **LIME**. The model is served in a Streamlit web app that loads saved model and explainer artifacts and never retrains.

- **Live app:** https://hmda-explainable-ml.streamlit.app/
- **Data:** Home Mortgage Disclosure Act (HMDA) loan-level data, 2024, Oregon. Only originated (`action_taken = 1`) and denied (`action_taken = 3`) applications are used. The data comes from the [CFPB / FFIEC Data Browser](https://ffiec.cfpb.gov/data-browser/) and is US public data.
- **Task:** binary classification. The target is `P(denied)`, and 18.5% of applications are denials.
- **Final model:** LightGBM. Test ROC-AUC is 0.870, against 0.800 for the logistic-regression baseline.

## Results at a glance

| | |
|---|---|
| Rows | 99,895 raw → 86,593 after cleaning → **50,000 stratified sample** (seed 42) → 40,000 train / 10,000 test |
| Features | **23 useful inputs**: 10 numeric and 13 categorical (see `src/config.py`) |
| Models compared (GridSearchCV, 5-fold CV ROC-AUC) | Logistic regression 0.7964 · Random forest 0.8658 · XGBoost 0.8675 · **LightGBM 0.8683** |
| Final test set (LightGBM) | ROC-AUC 0.870 · PR-AUC 0.717 · log loss 0.304 · F1 0.639 at the 0.33 threshold chosen on out-of-fold predictions |
| Gain over the interpretable baseline | ΔAUC = +0.069 (bootstrap 95% CI 0.059–0.078) |
| Explanations, 50 random test cases | LIME R² mean 0.23 / median 0.19 · SHAP reconstruction error ≤ 2e-08 · top-3 agreement mean 0.65 / median 0.67 · directional agreement 0.98 |

## Repository layout

```
app/streamlit_app.py         Web app (loads artifacts only)
src/config.py                Feature list, exclusions with reasons, code labels, validation ranges
src/data.py                  Cleaning rules + 50k stratified sample + train/test split
src/eda.py                   EDA figures and tables, including the leakage audit
src/train.py                 GridSearchCV tuning of 4 model families, MLflow logging, test evaluation
src/explain.py               Shared SHAP + LIME engine (used by the app AND the evaluation)
src/build_explainers.py      Builds and saves the SHAP/LIME explainer artifacts
src/evaluate_explanations.py 50-case evaluation, representative cases, LIME seed stability
src/lime_ablation.py         Sensitivity of LIME to its discretisation setting
artifacts/                   model.joblib, SHAP background, LIME training sample, explainer_config.json, metadata.json
data/processed/              The 50k modelling sample and the exact train/test split
experiments/                 mlflow.db (all runs), CV results per model, test metrics, explanation results
reports/figures/             All figures used in the report
scripts/                     download_data.sh, run_pipeline.sh
```

## Run the app locally

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.13 or 3.14 (both tested)
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Reproduce everything from scratch

```bash
pip install -r requirements-dev.txt
bash scripts/run_pipeline.sh          # downloads the raw CSV if missing (~38 MB), then runs all steps
python -m src.lime_ablation           # optional LIME sensitivity check
```

Every random step uses seed 42: the sample, the split, the CV folds, the searches, the explainer background data and LIME. The raw CSV is not committed because of its size. `scripts/download_data.sh` fetches it from the official API:
`https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?states=OR&years=2024&actions_taken=1,3`

### Experiment records

All 38 grid configurations are logged to MLflow, with nested runs per model family and a `FINAL_lightgbm` run:

```bash
mlflow ui --backend-store-uri sqlite:///experiments/mlflow.db
```

The same results are exported as CSV files: `experiments/cv_results_*.csv`, `model_comparison_cv.csv` and `test_metrics.csv`.

## Methodology notes

- **No leakage.**
  - Cleaning uses fixed domain rules only.
  - Baseline one-hot encoding uses `pd.get_dummies`, with the dummy columns fixed from the training set and the test set reindexed to them.
  - Scaling (`StandardScaler`) sits inside an sklearn Pipeline and is refitted per CV fold.
  - Hyperparameters are tuned with `GridSearchCV` (5-fold stratified CV, ROC-AUC, seed 42) over `n_estimators`, `max_depth` and `learning_rate` (C for the baseline). No class weights are used.
  - The decision threshold is chosen on out-of-fold training predictions from a manual `StratifiedKFold` loop.
  - The test set is used once.
- **Leaky columns removed.** The audit is in `experiments/leakage_audit.csv`.
  - Interest rate, rate spread and loan costs are missing for 100% of denials.
  - `hoepa_status` is "not applicable" for 100% of denials.
  - `preapproval = yes` never occurs with a denial.
  - `initially_payable_to_institution = 3` only occurs for denials.
- **Fairness.** Race, ethnicity, sex and the tract minority percentage are excluded as inputs.
- **Explanations are comparable.**
  - SHAP (TreeExplainer, interventional, 200-row background) and LIME (quartile discretisation, 5,000 samples) both explain the same quantity, `P(denied)`, on the probability scale.
  - Both work over the same 23 original features. Tree models use integer codes for categoricals, so no one-hot mapping is needed.

## Deploying on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to share.streamlit.io, choose **Create app**, then pick the repo, branch `main`, and main file `app/streamlit_app.py`.
3. Under Advanced settings choose Python 3.13 or 3.14 (both tested), then click Deploy.

## Team and AI use

See the project report. AI assistance (Claude) was used for code scaffolding and drafting. All results were produced by the scripts in this repository.
