"""Evaluate the LIME + SHAP pipeline on 50 random held-out test observations.

Outputs (experiments/ and reports/figures/):
* explanations_eval_50.csv        one row per observation (column in_first_30 marks the 30-case subset)
* explanations_summary.csv        mean / median / std / min / max of each diagnostic (all 50)
* explanations_summary_30.csv     the same for the first 30 of the random sample (brief, section 3)

The brief asks for 30 observations in its evaluation section and mentions 50 in
its report section. We explain 50 random test rows; because the sample order is
itself random, the first 30 of them are a random sample of 30. Summary
statistics are reported for both; the representative cases, the distribution
figure and the seed-stability observation are taken from the 30.
* representative_cases.json       the three cases discussed in the report
* seed_stability.csv / .json      LIME with 5 random seeds on one observation
* figures: distributions, case comparisons, seed stability, global SHAP

Run:  python -m src.evaluate_explanations
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from . import config as C
from .explain import ExplanationEngine

N_EVAL = 50
N_MAIN = 30
SEEDS = [0, 1, 2, 3, 4]
BLUE, ORANGE = "#2b6cb0", "#dd6b20"


def plot_case(e, title, fname, k=8):
    t = e.table()
    feats = list(dict.fromkeys(list(t.shap.abs().sort_values(ascending=False).index[:k]) +
                               list(t.lime.abs().sort_values(ascending=False).index[:k])))[:12][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.45 * len(feats) + 1.6), sharey=True)
    for ax, col, name in [(axes[0], "shap", "SHAP value"), (axes[1], "lime", "LIME weight")]:
        v = t.loc[feats, col]
        ax.barh([C.FEATURE_LABELS[f] for f in feats], v, color=[ORANGE if x > 0 else BLUE for x in v])
        ax.axvline(0, color="k", lw=.7); ax.set_xlabel(f"{name} (Δ P(denied))")
    axes[0].set_title(f"SHAP  base={e.shap_base:.3f}  recon={e.shap_recon:.3f}")
    axes[1].set_title(f"LIME  R²={e.lime_r2:.3f}  surrogate={e.lime_local_pred:.3f}")
    fig.suptitle(f"{title}\nP(denied)={e.p_denied:.3f} | top-3 agreement={e.top3_agreement:.2f}", fontsize=11)
    fig.tight_layout(); fig.savefig(C.FIGURES / fname, dpi=150); plt.close(fig)


def main():
    eng = ExplanationEngine()
    test = pd.read_csv(C.PROCESSED / "test.csv")
    sample = test.sample(N_EVAL, random_state=C.RANDOM_STATE)

    rows, exps = [], {}
    for i, (idx, r) in enumerate(sample.iterrows()):
        e = eng.explain(r.to_frame().T.astype(test.dtypes.to_dict()), seed=C.RANDOM_STATE)
        exps[idx] = e
        rho = spearmanr(e.shap_values.abs(), e.lime_weights.abs()).statistic
        rows.append({
            "test_index": idx, "y_true": int(r[C.TARGET]), "p_denied": e.p_denied,
            "lime_r2": e.lime_r2, "lime_surrogate_pred": e.lime_local_pred,
            "lime_abs_pred_gap": abs(e.lime_local_pred - e.p_denied),
            "shap_base": e.shap_base, "shap_recon": e.shap_recon, "shap_abs_error": e.shap_abs_error,
            "top3_agreement": e.top3_agreement, "n_shared_top3": len(e.shared),
            "directional_agreement": e.directional_agreement, "rank_corr_abs_importance": rho,
            "top3_shap": "|".join(e.top3_shap), "top3_lime": "|".join(e.top3_lime),
        })
        print(f"{i+1:2d}/{N_EVAL} p={e.p_denied:.3f} R2={e.lime_r2:.3f} err={e.shap_abs_error:.1e} agree={e.top3_agreement:.2f}")
    ev = pd.DataFrame(rows)
    ev["in_first_30"] = np.arange(len(ev)) < N_MAIN
    ev.to_csv(C.EXPERIMENTS / "explanations_eval_50.csv", index=False)
    ev50, ev = ev, ev[ev.in_first_30].copy()   # analyses below use the 30-case subset

    metrics = ["lime_r2", "lime_abs_pred_gap", "shap_abs_error", "top3_agreement",
               "directional_agreement", "rank_corr_abs_importance"]
    ev50[metrics].agg(["count", "mean", "median", "std", "min", "max"]).T.to_csv(C.EXPERIMENTS / "explanations_summary.csv")
    summ = ev[metrics].agg(["count", "mean", "median", "std", "min", "max"]).T
    summ.to_csv(C.EXPERIMENTS / "explanations_summary_30.csv")
    agree_dist = ev.n_shared_top3.value_counts().sort_index()
    print(summ.round(4)); print(agree_dist)

    # ---- representative cases
    cand1 = ev[ev.top3_agreement >= 2 / 3].sort_values("lime_r2", ascending=False)  # best fit among strong agreement
    case1 = cand1.iloc[0] if len(cand1) else ev.sort_values("lime_r2").iloc[-1]
    case2 = ev.sort_values("lime_r2").iloc[0]
    rest = ev[~ev.test_index.isin([case1.test_index, case2.test_index])]
    case3 = rest.sort_values(["top3_agreement", "rank_corr_abs_importance"]).iloc[0]
    cases = {}
    for name, row, fname in [("high_fidelity_strong_agreement", case1, "case1_high_fidelity_agreement.png"),
                             ("low_lime_fidelity", case2, "case2_low_fidelity.png"),
                             ("lime_shap_disagreement", case3, "case3_disagreement.png")]:
        e = exps[row.test_index]
        plot_case(e, name.replace("_", " ").title(), fname)
        t = e.table()
        x = sample.loc[row.test_index, C.FEATURES].to_dict()
        cases[name] = {"test_index": int(row.test_index), "y_true": int(row.y_true), "figure": fname,
                       **{k: (float(v) if isinstance(v, (float, np.floating, int, np.integer)) else v)
                          for k, v in row.items() if k not in ("test_index", "y_true")},
                       "features": {k: float(v) for k, v in x.items()},
                       "top_features": t.head(6)[["shap", "lime", "lime_rule"]].round(4).reset_index()
                                       .rename(columns={"index": "feature"}).to_dict("records")}
    (C.EXPERIMENTS / "representative_cases.json").write_text(json.dumps(cases, indent=2, default=float))

    # ---- distributions figure
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    axes[0].hist(ev.lime_r2, bins=15, color=BLUE); axes[0].set_title("LIME local fidelity (R²)")
    axes[1].hist(np.log10(ev.shap_abs_error.clip(lower=1e-12)), bins=15, color=BLUE)
    axes[1].set_title("SHAP |reconstruction error| (log10)")
    agree_dist.reindex([0, 1, 2, 3], fill_value=0).plot.bar(ax=axes[2], color=ORANGE)
    axes[2].set_title("Top-3 features shared (of 3)"); axes[2].tick_params(axis="x", rotation=0)
    axes[3].scatter(ev.p_denied, ev.lime_r2, c=ev.top3_agreement, cmap="viridis")
    axes[3].set_xlabel("P(denied)"); axes[3].set_ylabel("LIME R²"); axes[3].set_title("Fidelity vs prediction")
    fig.tight_layout(); fig.savefig(C.FIGURES / "eval_distributions.png", dpi=150); plt.close(fig)

    # ---- seed stability on one observation (the median-fidelity case)
    obs_idx = ev.iloc[(ev.lime_r2 - ev.lime_r2.median()).abs().argsort().iloc[0]].test_index
    x = sample.loc[[obs_idx]]
    srows, weights = [], {}
    for s in SEEDS:
        e = eng.explain(x, seed=s)
        w = e.lime_weights
        weights[s] = w
        order = list(w.abs().sort_values(ascending=False).index)
        srows.append({"seed": s, "lime_r2": e.lime_r2, "surrogate_pred": e.lime_local_pred,
                      "p_denied": e.p_denied, "top3": "|".join(order[:3]), "top5": "|".join(order[:5]),
                      "top3_agreement_with_shap": e.top3_agreement})
    sdf = pd.DataFrame(srows)
    W = pd.DataFrame(weights)
    W.to_csv(C.EXPERIMENTS / "seed_stability_weights.csv")
    sdf.to_csv(C.EXPERIMENTS / "seed_stability.csv", index=False)

    def jacc(a, b):
        a, b = set(a.split("|")), set(b.split("|"))
        return len(a & b) / len(a | b)
    pairs = [(i, j) for i in range(len(SEEDS)) for j in range(i + 1, len(SEEDS))]
    top3_counts = pd.Series("|".join(sdf.top3).split("|")).value_counts()
    stab = {
        "test_index": int(obs_idx), "seeds": SEEDS,
        "identical_top3_sets": int(sdf.top3.apply(lambda t: frozenset(t.split("|"))).nunique() == 1),
        "identical_top3_order": int(sdf.top3.nunique() == 1),
        "mean_pairwise_jaccard_top3": float(np.mean([jacc(sdf.top3[i], sdf.top3[j]) for i, j in pairs])),
        "mean_pairwise_jaccard_top5": float(np.mean([jacc(sdf.top5[i], sdf.top5[j]) for i, j in pairs])),
        "top3_feature_frequency": top3_counts.to_dict(),
        "lime_r2_mean": float(sdf.lime_r2.mean()), "lime_r2_std": float(sdf.lime_r2.std()),
        "weight_cv_top5": (W.loc[W.abs().mean(axis=1).sort_values(ascending=False).index[:5]]
                           .apply(lambda r: float(r.std() / abs(r.mean())), axis=1).to_dict()),
        "mean_spearman_between_seeds": float(np.mean([spearmanr(W[SEEDS[i]], W[SEEDS[j]]).statistic for i, j in pairs])),
    }
    (C.EXPERIMENTS / "seed_stability.json").write_text(json.dumps(stab, indent=2))
    print(sdf); print(json.dumps(stab, indent=2))

    top = W.abs().mean(axis=1).sort_values(ascending=False).index[:8][::-1]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k, s in enumerate(SEEDS):
        ax.scatter(W.loc[top, s], np.arange(len(top)) + (k - 2) * 0.08, label=f"seed {s}", s=25)
    ax.set_yticks(range(len(top))); ax.set_yticklabels([C.FEATURE_LABELS[f] for f in top])
    ax.axvline(0, color="k", lw=.7); ax.set_xlabel("LIME weight (Δ P(denied))"); ax.legend(fontsize=8)
    ax.set_title(f"LIME seed stability (test obs {obs_idx}), mean Jaccard top-3 = {stab['mean_pairwise_jaccard_top3']:.2f}")
    fig.tight_layout(); fig.savefig(C.FIGURES / "seed_stability.png", dpi=150); plt.close(fig)

    # ---- global SHAP view (context for the report)
    g = test.sample(1000, random_state=1)[C.FEATURES]
    sv = np.asarray(eng.shap.shap_values(g))
    if sv.ndim == 3:
        sv = sv[..., 1]
    plt.figure()
    shap.summary_plot(sv, g.rename(columns=C.FEATURE_LABELS), show=False, max_display=15)
    plt.title("Global SHAP (probability scale), 1,000 test rows"); plt.tight_layout()
    plt.savefig(C.FIGURES / "shap_global_beeswarm.png", dpi=150, bbox_inches="tight"); plt.close()
    pd.Series(np.abs(sv).mean(0), index=C.FEATURES).sort_values(ascending=False) \
        .to_csv(C.EXPERIMENTS / "shap_global_importance.csv", header=["mean_abs_shap"])


if __name__ == "__main__":
    main()
