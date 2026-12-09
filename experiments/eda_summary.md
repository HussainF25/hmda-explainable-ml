# EDA summary (training split)

## Cleaning log

| step                                                            |   rows |
|:----------------------------------------------------------------|-------:|
| raw rows                                                        |  99895 |
| action_taken in {1 originated, 3 denied}                        |  99895 |
| drop partially-exempt reporters (Exempt / 1111 codes)           |  99311 |
| drop rows missing core fields (LTV, DTI, value, term, age, ...) |  88102 |
| keep 1-4 unit dwellings with a valid loan purpose               |  88098 |
| drop implausible values (e.g. income <= 0, LTV > 150%)          |  86721 |
| drop exact duplicate rows                                       |  86593 |
| stratified random sample (seed 42)                              |  50000 |

Train rows: 40,000; test rows: 10,000; denial rate 0.185

## Leakage audit

| column                           | check                                |   approved |   denied |
|:---------------------------------|:-------------------------------------|-----------:|---------:|
| interest_rate                    | share missing / NA                   |      0.006 |    1     |
| rate_spread                      | share missing / NA                   |      0.093 |    1     |
| total_loan_costs                 | share missing / NA                   |      0.324 |    1     |
| origination_charges              | share missing / NA                   |      0.318 |    1     |
| lender_credits                   | share missing / NA                   |      0.797 |    1     |
| hoepa_status                     | share with code 3                    |      0.086 |    1     |
| initially_payable_to_institution | share with code 3                    |      0     |    0.077 |
| preapproval                      | share with code 1                    |      0.03  |    0     |
| loan_to_value_ratio              | share missing (kept, complete cases) |      0.047 |    0.117 |
| property_value                   | share missing (kept, complete cases) |      0.019 |    0.067 |
| debt_to_income_ratio             | share missing (kept, complete cases) |      0.052 |    0.099 |
| loan_term                        | share missing (kept, complete cases) |      0.014 |    0.042 |

## Spearman correlation with denial

|                                   |    rho |
|:----------------------------------|-------:|
| debt_to_income_ratio              |  0.276 |
| loan_purpose                      |  0.251 |
| loan_amount                       | -0.211 |
| open_end_line_of_credit           | -0.199 |
| lien_status                       |  0.197 |
| income                            | -0.19  |
| has_coapplicant                   | -0.115 |
| interest_only_payment             | -0.111 |
| applicant_age                     |  0.096 |
| loan_to_value_ratio               | -0.082 |
| loan_term                         | -0.078 |
| construction_method               |  0.059 |
| submission_of_application         | -0.056 |
| loan_type                         | -0.04  |
| property_value                    | -0.038 |
| balloon_payment                   | -0.038 |
| tract_to_msa_income_percentage    | -0.037 |
| occupancy_type                    |  0.037 |
| ffiec_msa_md_median_family_income | -0.03  |
| total_units                       |  0.019 |
| business_or_commercial_purpose    | -0.019 |
| tract_median_age_of_housing_units |  0.019 |
| conforming_loan_limit             |  0.002 |

## Highly correlated pairs (|rho| > 0.7)

- loan_amount vs lien_status: -0.70

## Numeric summary

|                                   |   count |      mean |       std |      min |      25% |       50% |       75% |            max |
|:----------------------------------|--------:|----------:|----------:|---------:|---------:|----------:|----------:|---------------:|
| loan_amount                       |   40000 | 290289    | 230933    |  5000    |  95000   | 265000    | 425000    |      2.945e+06 |
| income                            |   40000 |    146.96 |    124.52 |     1    |     80   |    116    |    172.25 |   1985         |
| property_value                    |   40000 | 573917    | 307654    | 15000    | 395000   | 505000    | 665000    |      4.955e+06 |
| loan_to_value_ratio               |   40000 |     70.56 |     22.88 |     1.27 |     57.1 |     75.29 |     89.68 |    148.06      |
| debt_to_income_ratio              |   40000 |     40.54 |     11.95 |    15    |     33   |     41    |     48    |     65         |
| loan_term                         |   40000 |    336.98 |     57.1  |    12    |    360   |    360    |    360    |    480         |
| applicant_age                     |   40000 |     48.68 |     14.63 |    22    |     40   |     50    |     60    |     78         |
| tract_to_msa_income_percentage    |   40000 |    107.03 |     31.63 |    21    |     87   |    102    |    125    |    264         |
| ffiec_msa_md_median_family_income |   40000 | 101406    |  15594.2  | 76000    |  89100   | 100300    | 116900    | 116900         |
| tract_median_age_of_housing_units |   40000 |     38.32 |     14.92 |     0    |     28   |     40    |     46    |     80         |