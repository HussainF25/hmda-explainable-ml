"""Exploratory data analysis: figures + summary tables for the report.

Run:  python -m src.eda
EDA statistics are computed on the TRAINING split only (test set kept unseen),
except the raw-data leakage audit, which inspects columns we then drop.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import config as C
from .data import load_modelling_table, load_raw, split

sns.set_theme(style="whitegrid", context="notebook")
BLUE, ORANGE = "#2b6cb0", "#dd6b20"


def save(fig, name):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(C.FIGURES / name, dpi=150)
    plt.close(fig)


def leakage_audit(raw: pd.DataFrame) -> pd.DataFrame:
    """Show why post-decision columns must be dropped."""
    rows = []
    r = raw[raw.action_taken.isin([1, 3])]
    for col in ["interest_rate", "rate_spread", "total_loan_costs", "origination_charges", "lender_credits"]:
        miss = r.groupby("action_taken")[col].apply(lambda s: (s.isna() | s.astype(str).isin(["NA", "Exempt"])).mean())
        rows.append({"column": col, "check": "share missing / NA",
                     "approved": miss.get(1), "denied": miss.get(3)})
    for col, code in [("hoepa_status", 3), ("initially_payable_to_institution", 3), ("preapproval", 1)]:
        share = r.groupby("action_taken")[col].apply(lambda s: (s == code).mean())
        rows.append({"column": col, "check": f"share with code {code}",
                     "approved": share.get(1), "denied": share.get(3)})
    for col in ["loan_to_value_ratio", "property_value", "debt_to_income_ratio", "loan_term"]:
        miss = r.groupby("action_taken")[col].apply(lambda s: (s.isna() | s.astype(str).isin(["NA", "Exempt"])).mean())
        rows.append({"column": col, "check": "share missing (kept, complete cases)",
                     "approved": miss.get(1), "denied": miss.get(3)})
    return pd.DataFrame(rows)


def anomalies(raw: pd.DataFrame) -> pd.DataFrame:
    """Counts of missing, exempt and implausible values in the raw extract."""
    num = lambda c: pd.to_numeric(raw[c], errors="coerce")
    ltv, pv, inc = num("loan_to_value_ratio"), num("property_value"), raw["income"]
    rows = [
        ("Rows with any 'Exempt' value (partially exempt lenders)", int(raw.astype(str).isin(["Exempt"]).any(axis=1).sum())),
        ("Income missing", int(inc.isna().sum())),
        ("Income zero or negative", int((inc <= 0).sum())),
        ("Combined LTV missing / not numeric", int(ltv.isna().sum())),
        ("Combined LTV above 150%", int((ltv > 150).sum())),
        ("Property value missing / not numeric", int(pv.isna().sum())),
        ("Debt-to-income missing", int(raw["debt_to_income_ratio"].isna().sum())),
        ("Applicant age not reported (8888)", int((raw["applicant_age"].astype(str) == "8888").sum())),
        ("Dwellings with 5 or more units", int((~raw["total_units"].astype(str).isin(["1", "2", "3", "4"])).sum())),
    ]
    return pd.DataFrame(rows, columns=["issue", "rows"])


def main():
    raw = load_raw()
    df, log = load_modelling_table(return_log=True)
    X_tr, X_te, y_tr, y_te = split(df)
    tr = X_tr.assign(denied=y_tr.values)

    audit = leakage_audit(raw)
    audit.to_csv(C.EXPERIMENTS / "leakage_audit.csv", index=False)
    anomalies(raw).to_csv(C.EXPERIMENTS / "eda_anomalies.csv", index=False)

    # 1. Class balance
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    tr.denied.map({0: "Approved", 1: "Denied"}).value_counts().plot.bar(ax=ax, color=[BLUE, ORANGE])
    ax.set_title("Outcome (training set)"); ax.set_ylabel("Applications"); ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)
    save(fig, "01_class_balance.png")

    # 2. Numeric distributions by outcome
    fig, axes = plt.subplots(2, 5, figsize=(17, 6.5))
    for ax, col in zip(axes.ravel(), C.NUMERIC_FEATURES):
        v = tr[col]
        logx = col in ("loan_amount", "income", "property_value")
        data = np.log10(v) if logx else v
        for lab, colr in [(0, BLUE), (1, ORANGE)]:
            sns.kdeplot(data[tr.denied == lab], ax=ax, color=colr, fill=True, alpha=.25, common_norm=False,
                        label="Denied" if lab else "Approved", warn_singular=False)
        ax.set_title(C.FEATURE_LABELS[col] + (" (log10)" if logx else ""), fontsize=10)
        ax.set_xlabel(""); ax.set_ylabel("")
    axes[0, 0].legend()
    save(fig, "02_numeric_by_outcome.png")

    # 3. Denial rate by categorical level
    fig, axes = plt.subplots(3, 5, figsize=(18, 10))
    for ax, col in zip(axes.ravel(), C.CATEGORICAL_FEATURES + ["debt_to_income_ratio", "applicant_age"]):
        g = tr.groupby(col).denied.agg(["mean", "size"])
        labels = C.CATEGORY_LABELS.get(col, {})
        g.index = [labels.get(i, i) if labels else (int(i) if float(i).is_integer() else i) for i in g.index]
        ax.barh([str(i) for i in g.index], g["mean"], color=ORANGE)
        for y, (m, n) in enumerate(zip(g["mean"], g["size"])):
            ax.text(m, y, f" {m:.0%} (n={n:,})", va="center", fontsize=7)
        ax.axvline(tr.denied.mean(), color="k", ls="--", lw=.8)
        ax.set_title(C.FEATURE_LABELS[col], fontsize=10); ax.set_xlim(0, min(1, g["mean"].max() * 1.6))
        ax.tick_params(labelsize=8)
    save(fig, "03_denial_rate_by_category.png")

    # 4. Correlation matrix (numeric + binary)
    fig, ax = plt.subplots(figsize=(12, 10))
    corr = tr.corr(method="spearman")
    sns.heatmap(corr, cmap="RdBu_r", center=0, ax=ax, annot=False, square=True, cbar_kws={"shrink": .7})
    ax.set_title("Spearman correlations (training set)")
    save(fig, "04_correlations.png")

    # 5. Leakage audit plot
    fig, ax = plt.subplots(figsize=(8, 4))
    a = audit.set_index("column")[["approved", "denied"]]
    a.plot.barh(ax=ax, color=[BLUE, ORANGE]); ax.set_xlabel("Share of applications")
    ax.set_title("Leakage audit by outcome")
    save(fig, "05_leakage_audit.png")

    # Tables
    desc = tr[C.NUMERIC_FEATURES].describe().T
    desc.to_csv(C.EXPERIMENTS / "eda_numeric_summary.csv")
    top_corr = corr["denied"].drop("denied").sort_values(key=np.abs, ascending=False)
    top_corr.to_csv(C.EXPERIMENTS / "eda_corr_with_target.csv")
    high_pairs = [(a_, b_, corr.loc[a_, b_]) for i, a_ in enumerate(corr) for b_ in corr.columns[i + 1:]
                  if abs(corr.loc[a_, b_]) > 0.7 and "denied" not in (a_, b_)]
    with open(C.EXPERIMENTS / "eda_summary.md", "w") as f:
        f.write("# EDA summary (training split)\n\n## Cleaning log\n\n")
        f.write(pd.DataFrame(log, columns=["step", "rows"]).to_markdown(index=False))
        f.write(f"\n\nTrain rows: {len(X_tr):,}; test rows: {len(X_te):,}; denial rate {y_tr.mean():.3f}\n\n")
        f.write("## Leakage audit\n\n" + audit.round(3).to_markdown(index=False))
        f.write("\n\n## Spearman correlation with denial\n\n" + top_corr.round(3).to_frame("rho").to_markdown())
        f.write("\n\n## Highly correlated pairs (|rho| > 0.7)\n\n")
        f.write("\n".join(f"- {a_} vs {b_}: {r:.2f}" for a_, b_, r in high_pairs) or "none")
        f.write("\n\n## Numeric summary\n\n" + desc.round(2).to_markdown())
    print(open(C.EXPERIMENTS / "eda_summary.md").read())


if __name__ == "__main__":
    main()
