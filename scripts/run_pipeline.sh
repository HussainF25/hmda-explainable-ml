#!/usr/bin/env bash
# Reproduce every result from the raw CSV. Takes ~15 minutes on a 4-core laptop.
set -euo pipefail
[ -f data/raw/hmda_2024_OR_actions_1_3.csv ] || bash scripts/download_data.sh
python -m src.data                   # clean + 50k stratified sample
python -m src.eda                    # figures + EDA tables
python -m src.train                  # CV tuning of 4 model families, MLflow logging, test metrics
python -m src.build_explainers       # SHAP + LIME explainer artifacts
python -m src.evaluate_explanations  # 50-case evaluation, cases, seed stability
