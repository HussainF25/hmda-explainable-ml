"""Central configuration: paths, feature definitions and code labels.

Everything that the training script, the explanation evaluation and the
Streamlit app must agree on lives here, so the three never drift apart.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "hmda_2024_OR_actions_1_3.csv"
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
EXPERIMENTS = ROOT / "experiments"
FIGURES = ROOT / "reports" / "figures"
REPORTS = ROOT / "reports"

RANDOM_STATE = 42
SAMPLE_SIZE = 50_000  # stratified sample of the cleaned data (team decision)
TEST_SIZE = 0.20
TARGET = "denied"  # 1 = application denied (action_taken 3), 0 = loan originated (action_taken 1)
CLASS_NAMES = ["Approved", "Denied"]

# ---------------------------------------------------------------------------
# Features kept for modelling (all known before the lender's decision)
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "loan_amount",                        # USD
    "income",                             # gross annual income, USD thousands
    "property_value",                     # USD
    "loan_to_value_ratio",                # combined LTV, %
    "debt_to_income_ratio",               # %, binned in source -> bin midpoint
    "loan_term",                          # months
    "applicant_age",                      # years, binned in source -> bin midpoint
    "tract_to_msa_income_percentage",     # tract median family income / metro median, %
    "ffiec_msa_md_median_family_income",  # metro-area median family income, USD
    "tract_median_age_of_housing_units",  # years
]

# Categorical features are stored as small integer codes (the HMDA codes).
CATEGORICAL_FEATURES = [
    "loan_type",
    "loan_purpose",
    "lien_status",
    "occupancy_type",
    "construction_method",
    "open_end_line_of_credit",
    "business_or_commercial_purpose",
    "interest_only_payment",
    "balloon_payment",
    "submission_of_application",
    "conforming_loan_limit",
    "total_units",
    "has_coapplicant",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columns deliberately excluded, with the reason (documented in README/report)
EXCLUDED = {
    "interest_rate, rate_spread, total_loan_costs, total_points_and_fees, origination_charges, "
    "discount_points, lender_credits": "post-decision: only filled in for originated loans (leakage)",
    "hoepa_status": "post-decision: code 3 'not applicable' for 100% of denials (perfect leak)",
    "initially_payable_to_institution": "post-decision: code 3 'not applicable' appears only for denials",
    "purchaser_type, denial_reason-1..4": "outcome fields (leakage)",
    "preapproval": "selection artefact: denied pre-approvals are filed as action 7, so value 1 never co-occurs with a denial in this extract",
    "aus-1..5, applicant/co-applicant_credit_score_type": "lender process fields, unknown to an applicant; 'not applicable' codes are outcome-correlated",
    "derived_race/ethnicity/sex, applicant_* race/ethnicity/sex, tract_minority_population_percent": "protected attributes / close proxies: excluded on fairness grounds",
    "lei, census_tract, county_code, derived_msa-md, state_code, activity_year": "identifiers or constants",
    "reverse_mortgage, negative_amortization, other_nonamortizing_features, prepayment_penalty_term, intro_rate_period, multifamily_affordable_units, manufactured_home_*": "near-constant or mostly missing",
    "derived_loan_product_type, derived_dwelling_category, tract_population, tract_owner_occupied_units, tract_one_to_four_family_homes": "redundant with kept features",
}

# ---------------------------------------------------------------------------
# Human-readable labels for the categorical codes (HMDA filing codes)
# ---------------------------------------------------------------------------
CATEGORY_LABELS = {
    "loan_type": {1: "Conventional", 2: "FHA-insured", 3: "VA-guaranteed", 4: "USDA / RHS"},
    "loan_purpose": {1: "Home purchase", 2: "Home improvement", 31: "Refinance",
                     32: "Cash-out refinance", 4: "Other purpose"},
    "lien_status": {1: "First lien", 2: "Subordinate lien"},
    "occupancy_type": {1: "Principal residence", 2: "Second residence", 3: "Investment property"},
    "construction_method": {1: "Site-built", 2: "Manufactured home"},
    "open_end_line_of_credit": {1: "Yes (HELOC)", 2: "No"},
    "business_or_commercial_purpose": {1: "Yes", 2: "No"},
    "interest_only_payment": {1: "Yes", 2: "No"},
    "balloon_payment": {1: "Yes", 2: "No"},
    "submission_of_application": {1: "Directly to lender", 2: "Through a broker / other"},
    "conforming_loan_limit": {1: "Conforming (C)", 0: "Non-conforming (NC)"},
    "total_units": {1: "1 unit", 2: "2 units", 3: "3 units", 4: "4 units"},
    "has_coapplicant": {1: "Yes", 0: "No"},
}

FEATURE_LABELS = {
    "loan_amount": "Loan amount ($)",
    "income": "Annual income ($ thousands)",
    "property_value": "Property value ($)",
    "loan_to_value_ratio": "Combined loan-to-value (%)",
    "debt_to_income_ratio": "Debt-to-income (%)",
    "loan_term": "Loan term (months)",
    "applicant_age": "Applicant age (years)",
    "tract_to_msa_income_percentage": "Neighbourhood income vs metro (%)",
    "ffiec_msa_md_median_family_income": "Metro median family income ($)",
    "tract_median_age_of_housing_units": "Median age of local housing (years)",
    "loan_type": "Loan type",
    "loan_purpose": "Loan purpose",
    "lien_status": "Lien status",
    "occupancy_type": "Occupancy",
    "construction_method": "Construction",
    "open_end_line_of_credit": "Open-end line of credit",
    "business_or_commercial_purpose": "Business purpose",
    "interest_only_payment": "Interest-only payments",
    "balloon_payment": "Balloon payment",
    "submission_of_application": "Application channel",
    "conforming_loan_limit": "Conforming loan limit",
    "total_units": "Dwelling units",
    "has_coapplicant": "Has co-applicant",
}

# Validation ranges for the app (domain caps also used in cleaning)
NUMERIC_RANGES = {
    "loan_amount": (5_000, 3_000_000),
    "income": (1, 2_000),
    "property_value": (10_000, 5_000_000),
    "loan_to_value_ratio": (1, 150),
    "debt_to_income_ratio": (10, 65),
    "loan_term": (12, 480),
    "applicant_age": (22, 78),
    "tract_to_msa_income_percentage": (10, 400),
    "ffiec_msa_md_median_family_income": (40_000, 200_000),
    "tract_median_age_of_housing_units": (0, 90),
}
