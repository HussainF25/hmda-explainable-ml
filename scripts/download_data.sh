#!/usr/bin/env bash
# Download the raw HMDA 2024 Oregon extract (originated + denied applications)
# from the official CFPB/FFIEC Data Browser API (public domain, ~38 MB).
set -euo pipefail
mkdir -p data/raw
curl -L --fail -o data/raw/hmda_2024_OR_actions_1_3.csv \
  "https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?states=OR&years=2024&actions_taken=1,3"
echo "Saved data/raw/hmda_2024_OR_actions_1_3.csv"
