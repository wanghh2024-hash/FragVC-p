#!/usr/bin/env python
"""External validation of FragVC-P GBM rankings against GDSC2A drug response.

The script matches molecules by RDKit canonical SMILES, evaluates the full
8,316-compound ranking on U251MG (or another GDSC model), and reports rank
correlation, bootstrap confidence intervals, permutation tests, PR/ROC AUC,
and enrichment among the highest-ranked compounds.
"""
import argparse, json, math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, hypergeom
from sklearn.metrics import average_precision_score, roc_auc_score
from rdkit import Chem
import matplotlib.pyplot as plt


def canon(s):
    if not isinstance(s, str) or not s:
        return None
    try:
        m = Chem.MolFromSmiles(s)
        # GDSC and LINCS frequently encode the same compound with different
        # stereochemical annotations.  The FragVC-P screen is a structure-level
        # screen, so use a non-isomeric canonical key for cross-dataset matching.
        return Chem.MolToSmiles(m, canonical=True, isomericSmiles=False) if m is not None else None
    except Exception:
        return None


def bootstrap_stat(x, y, fn, n=5000, seed=20260911):
    rng = np.random.default_rng(seed)
    vals = np.empty(n)
    m = len(x)
    for i in range(n):
        ix = rng.integers(0, m, m)
        vals[i] = fn(x[ix], y[ix])
    return {"estimate": float(fn(x, y)),
            "ci95_low": float(np.nanpercentile(vals, 2.5)),
            "ci95_high": float(np.nanpercentile(vals, 97.5)),
            "n_bootstrap": n}


def permutation_p(x, y, fn, n=10000, seed=20260911):
    rng = np.random.default_rng(seed)
    observed = abs(fn(x, y))
    more = 0
    for _ in range(n):
        yp = rng.permutation(y)
        more += abs(fn(x, yp)) >= observed
    return float((more + 1) / (n + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rankings", required=True)
    ap.add_argument("--gdsc", required=True)
    ap.add_argument("--model-id", default="SIDM00111")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sensitivity-quantile", type=float, default=0.25,
                    help="lowest ln(IC50) fraction labelled sensitive")
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--permutations", type=int, default=10000)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    r = pd.read_csv(args.rankings)
    d = pd.read_csv(args.gdsc)
    d = d[d.model_id.astype(str) == args.model_id].copy()
    # A GDSC model/drug pair can occur in both GDSC1 and GDSC2; average first.
    d["canonical_smiles"] = d.smiles.map(canon)
    d = d.dropna(subset=["canonical_smiles", "ln_ic50"])
    d = d.groupby(["canonical_smiles", "drug_name"], as_index=False).agg(
        ln_ic50=("ln_ic50", "mean"), n_measurements=("n_measurements", "sum"))
    r["canonical_smiles"] = r.smiles.map(canon)
    # Multiple stereochemical encodings can collapse to one non-isomeric key.
    # Keep the strongest predicted reversal for a unique compound-level rank.
    r = (r.dropna(subset=["canonical_smiles"])
           .sort_values("reversal_score", ascending=False)
           .drop_duplicates("canonical_smiles", keep="first")
           .reset_index(drop=True))
    # Prefer reversal_score (higher = stronger predicted disease reversal).
    cols = ["canonical_smiles", "smiles", "reversal_score", "rank_reversal",
            "reversal_all_score", "rank_reversal_all", "discordance_ratio",
            "rank_discordance", "discordance_top200_ratio",
            "rank_discordance_top200", "known_drug"]
    m = d.merge(r[cols], on="canonical_smiles", how="inner")
    m = m.sort_values("reversal_score", ascending=False).reset_index(drop=True)
    m["gdsc_rank_sensitive"] = m.ln_ic50.rank(method="average", ascending=True)
    threshold = float(m.ln_ic50.quantile(args.sensitivity_quantile))
    m["sensitive"] = (m.ln_ic50 <= threshold).astype(int)
    y = -m.ln_ic50.to_numpy(float)
    metrics = {"model_id": args.model_id, "n_gdsc_records": int(len(d)),
               "n_matched": int(len(m)), "n_full_screen_raw": int(pd.read_csv(args.rankings).shape[0]),
               "n_full_screen_unique_structure": int(len(r)),
               "sensitive_quantile": args.sensitivity_quantile,
               "sensitive_threshold_ln_ic50": threshold}
    # Correlations with measured sensitivity (-ln IC50).
    score_cols = {
        "reversal_score": "reversal_score",
        "reversal_all_score": "reversal_all_score",
        "discordance_ratio": "discordance_ratio",
        "discordance_top200_ratio": "discordance_top200_ratio",
    }
    for label, col in score_cols.items():
        x = m[col].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        xx, yy = x[ok], y[ok]
        sp = spearmanr(xx, yy).statistic; pe = pearsonr(xx, yy).statistic
        metrics[label] = {
            "spearman": bootstrap_stat(xx, yy, lambda a,b: spearmanr(a,b).statistic,
                                        args.bootstrap),
            "pearson": bootstrap_stat(xx, yy, lambda a,b: pearsonr(a,b).statistic,
                                       args.bootstrap),
            "spearman_permutation_p": permutation_p(xx, yy,
                lambda a,b: spearmanr(a,b).statistic, args.permutations),
            "n": int(len(xx)),
        }
    # Binary sensitivity discrimination, where larger score should indicate
    # sensitivity.  Scores are evaluated on all matched molecules.
    labels = m.sensitive.to_numpy(int)
    for label, col in score_cols.items():
        x = m[col].to_numpy(float)
        ok = np.isfinite(x)
        metrics[label]["roc_auc_sensitive"] = float(roc_auc_score(labels[ok], x[ok]))
        metrics[label]["pr_auc_sensitive"] = float(average_precision_score(labels[ok], x[ok]))
    # Enrichment of sensitive molecules among top fractions of the complete
    # FragVC-P ranking.  Hypergeometric p-value uses the matched set as universe.
    n = len(m); K = int(labels.sum())
    metrics["topk_enrichment"] = {}
    for frac in (0.01, 0.05, 0.10, 0.20):
        k = max(1, int(math.ceil(n * frac)))
        hit = int(labels[:k].sum())
        expected = k * K / n if n else float("nan")
        p = float(hypergeom.sf(hit - 1, n, K, k)) if n else float("nan")
        metrics["topk_enrichment"][f"top_{int(frac*100)}pct"] = {
            "k": k, "sensitive_hits": hit, "expected_random": expected,
            "fold_enrichment": float(hit / expected) if expected else None,
            "hypergeom_p": p,
        }
    # The same enrichment measured at fixed positions in the complete 8,316-
    # compound screen (only matched compounds can contribute an observed hit).
    full_n = int(pd.read_csv(args.rankings).shape[0])
    full_screen = {"n_full_screen": full_n}
    rank_series = m.rank_reversal.to_numpy(float)
    for frac in (0.01, 0.05, 0.10, 0.20):
        cutoff = max(1, int(math.ceil(full_n * frac)))
        hit = int(labels[rank_series <= cutoff].sum())
        eligible = int((rank_series <= cutoff).sum())
        expected = cutoff * K / full_n
        conditional_expected = eligible * K / n if n else float("nan")
        conditional_p = float(hypergeom.sf(hit - 1, n, K, eligible)) if n else float("nan")
        full_screen[f"top_{int(frac*100)}pct"] = {
            "cutoff_rank": cutoff, "matched_compounds_in_window": eligible,
            "sensitive_hits": hit, "expected_random_if_uniform": expected,
            "fold_enrichment": float(hit / expected) if expected else None,
            "expected_random_conditional_on_matched": conditional_expected,
            "conditional_fold_enrichment": float(hit / conditional_expected) if conditional_expected else None,
            "conditional_hypergeom_p": conditional_p,
        }
    metrics["full_screen_topk"] = full_screen
    # Save matched table and machine-readable summary.
    m.to_csv(out / "u251mg_gdsc_matched.csv", index=False)
    with open(out / "u251mg_gdsc_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=180)
    ax.scatter(m.reversal_score, -m.ln_ic50, s=18, alpha=.72, c=m.sensitive,
               cmap="coolwarm", edgecolors="none")
    rho = metrics["reversal_score"]["spearman"]["estimate"]
    ax.set(xlabel="FragVC-P reversal score", ylabel="GDSC sensitivity (−ln IC50)",
           title=f"U251MG external validation (n={len(m)}, Spearman ρ={rho:.2f})")
    fig.tight_layout(); fig.savefig(out / "u251mg_reversal_vs_gdsc.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 4.8), dpi=180)
    order = np.arange(1, len(m)+1)
    ax.plot(order, m.ln_ic50.sort_values().to_numpy(), lw=1.8, color="#455a64",
            label="GDSC ln(IC50), sorted sensitive→resistant")
    # mark positions of the top-ranked compounds in the FragVC-P ordering
    topn = min(20, len(m)); top = m.iloc[:topn]
    ax.scatter(top.index + 1, top.ln_ic50, s=22, color="#d84315", label="FragVC-P top 20")
    ax.set(xlabel="Matched compounds (GDSC sensitivity rank)", ylabel="ln IC50",
           title="Full matched ranking: FragVC-P priority vs measured response")
    ax.legend(frameon=True, fontsize=8); fig.tight_layout()
    fig.savefig(out / "u251mg_full_rank_comparison.png"); plt.close(fig)

    # Direct rank-vs-rank view for every matched compound (lower GDSC rank is
    # more sensitive; lower FragVC rank is more strongly prioritized).
    fig, ax = plt.subplots(figsize=(5.6, 5.2), dpi=180)
    fr = np.arange(1, len(m) + 1)
    gr = m.ln_ic50.rank(method="average", ascending=True).to_numpy()
    ax.scatter(fr, gr, s=22, alpha=.78, c=m.sensitive, cmap="coolwarm", edgecolors="none")
    ax.plot([1, len(m)], [1, len(m)], "--", color="#78909c", lw=1)
    ax.set(xlabel="FragVC-P reversal rank (1 = top)", ylabel="GDSC ln(IC50) rank (1 = sensitive)",
           title=f"All matched drugs: rank agreement (n={len(m)})")
    fig.tight_layout(); fig.savefig(out / "u251mg_rank_vs_groundtruth.png"); plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
