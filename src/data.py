"""Load and clean the HMDA 2024 Oregon extract.

All cleaning rules are fixed, domain-based rules (no statistics are learned
from the data here), so applying them before the train/test split cannot leak
information from the test set. Anything that is *learned* (scaling, encoding
for the linear model) happens inside sklearn Pipelines fitted on training
folds only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C

DTI_MAP = {"<20%": 15.0, "20%-<30%": 25.0, "30%-<36%": 33.0, "50%-60%": 55.0, ">60%": 65.0}
AGE_MAP = {"<25": 22.0, "25-34": 30.0, "35-44": 40.0, "45-54": 50.0,
           "55-64": 60.0, "65-74": 70.0, ">74": 78.0}
EXEMPT_CODES = {"Exempt", "1111", 1111}


def _dti(v):
    if pd.isna(v):
        return np.nan
    s = str(v)
    if s in DTI_MAP:
        return DTI_MAP[s]
    try:
        return float(s)  # 36..49 are reported exactly
    except ValueError:
        return np.nan


def load_raw(path=C.RAW_CSV) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def clean(raw: pd.DataFrame, return_log: bool = False):
    """Return a modelling table with FEATURES + TARGET (and a cleaning log)."""
    log = [("raw rows", len(raw))]
    d = raw[raw["action_taken"].isin([1, 3])].copy()
    d[C.TARGET] = (d["action_taken"] == 3).astype(int)
    log.append(("action_taken in {1 originated, 3 denied}", len(d)))

    d = d.rename(columns={"open-end_line_of_credit": "open_end_line_of_credit"})

    # Rows reported as "Exempt" (small lenders with partial exemption) carry no data
    ex_cols = ["loan_term", "property_value", "loan_to_value_ratio", "debt_to_income_ratio",
               "open_end_line_of_credit", "business_or_commercial_purpose",
               "interest_only_payment", "balloon_payment", "submission_of_application"]
    mask_ex = np.zeros(len(d), bool)
    for c in ex_cols:
        mask_ex |= d[c].astype(str).isin({"Exempt", "1111"}).to_numpy()
    d = d[~mask_ex]
    log.append(("drop partially-exempt reporters (Exempt / 1111 codes)", len(d)))

    # Numeric conversions
    for c in ["loan_amount", "income", "property_value", "loan_to_value_ratio", "loan_term",
              "tract_to_msa_income_percentage", "ffiec_msa_md_median_family_income",
              "tract_median_age_of_housing_units"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["debt_to_income_ratio"] = d["debt_to_income_ratio"].map(_dti)
    d["applicant_age"] = d["applicant_age"].astype(str).map(AGE_MAP)

    # Derived / recoded categoricals
    co_age = d["co-applicant_age"].astype(str)
    d["has_coapplicant"] = (co_age != "9999").astype(int)
    d["conforming_loan_limit"] = d["conforming_loan_limit"].map({"C": 1, "NC": 0})
    d["total_units"] = pd.to_numeric(d["total_units"], errors="coerce")  # '5-24' etc -> NaN

    # Complete-case analysis on the core financial fields. Missingness differs by
    # outcome (e.g. LTV missing for 11.7% of denials vs 4.7% of approvals) because
    # applications that stop early never get an appraisal; imputing would let the
    # model learn "missing => denied", which is a process artefact, not a risk signal.
    before = len(d)
    d = d.dropna(subset=C.NUMERIC_FEATURES + ["conforming_loan_limit", "total_units"])
    log.append(("drop rows missing core fields (LTV, DTI, value, term, age, ...)", len(d)))

    # Scope: 1-4 unit residential, valid loan purpose
    d = d[d["total_units"].between(1, 4) & d["loan_purpose"].isin([1, 2, 31, 32, 4])]
    log.append(("keep 1-4 unit dwellings with a valid loan purpose", len(d)))

    # Domain sanity caps (fixed, not learned)
    ok = np.ones(len(d), bool)
    for c, (lo, hi) in C.NUMERIC_RANGES.items():
        ok &= d[c].between(lo, hi).to_numpy()
    d = d[ok]
    log.append(("drop implausible values (e.g. income <= 0, LTV > 150%)", len(d)))

    for c in C.CATEGORICAL_FEATURES:
        d[c] = d[c].astype(int)

    d = d.drop_duplicates(subset=C.FEATURES + [C.TARGET])
    log.append(("drop exact duplicate rows", len(d)))

    out = d[C.FEATURES + [C.TARGET]].reset_index(drop=True)
    return (out, log) if return_log else out


def sample(df: pd.DataFrame, n: int = C.SAMPLE_SIZE) -> pd.DataFrame:
    """Stratified (by outcome) random sample of the cleaned data, fixed seed."""
    if n is None or n >= len(df):
        return df
    s, _ = train_test_split(df, train_size=n, stratify=df[C.TARGET], random_state=C.RANDOM_STATE)
    return s.reset_index(drop=True)


def load_modelling_table(return_log: bool = False):
    """Raw CSV -> cleaned -> stratified 50k sample (the dataset used everywhere)."""
    df, log = clean(load_raw(), return_log=True)
    df = sample(df)
    log.append((f"stratified random sample (seed {C.RANDOM_STATE})", len(df)))
    return (df, log) if return_log else df


def split(df: pd.DataFrame):
    X, y = df[C.FEATURES], df[C.TARGET]
    return train_test_split(X, y, test_size=C.TEST_SIZE, stratify=y, random_state=C.RANDOM_STATE)


if __name__ == "__main__":
    df, log = load_modelling_table(return_log=True)
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.PROCESSED / "modelling_sample_50k.csv", index=False)
    for step, n in log:
        print(f"{n:>8,}  {step}")
    print(df[C.TARGET].value_counts(normalize=True))
    print(df.describe().T)
