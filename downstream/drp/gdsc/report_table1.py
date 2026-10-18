"""Aggregate the CV folds and lay the result next to CSG2A's published Table 1."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Bang et al. 2024, Bioinformatics 40(Suppl 1):i130-i139, Table 1.
# Cell-line drug-response prediction on GDSC, 10-fold CV, mean +/- sd.
PUBLISHED = {
    "mixed": {
        "RF": (1.212, 0.017, 0.905, 0.003), "SVM": (1.126, 0.016, 0.918, 0.002),
        "GraphDRP": (1.217, 0.014, 0.904, 0.002), "PathDNN": (1.154, 0.011, 0.928, 0.002),
        "Precily": (1.138, 0.016, 0.917, 0.002), "DRPreter": (1.104, 0.078, 0.922, 0.011),
        "DeepCoVDR": (1.019, 0.015, 0.935, 0.002), "DeepTTA": (0.974, 0.010, 0.940, 0.001),
        "CSG2A": (0.942, 0.011, 0.944, 0.001),
    },
    "cell_blind": {
        "RF": (1.347, 0.058, 0.881, 0.010), "SVM": (1.346, 0.062, 0.881, 0.011),
        "GraphDRP": (1.457, 0.050, 0.859, 0.010), "PathDNN": (1.595, 0.076, 0.862, 0.014),
        "Precily": (1.471, 0.063, 0.856, 0.013), "DRPreter": (1.495, 0.070, 0.852, 0.013),
        "DeepCoVDR": (1.394, 0.069, 0.875, 0.012), "DeepTTA": (1.352, 0.060, 0.881, 0.011),
        "CSG2A": (1.342, 0.059, 0.883, 0.010),
    },
    "drug_blind": {
        "RF": (2.671, 0.579, 0.406, 0.256), "SVM": (2.268, 0.437, 0.520, 0.177),
        "GraphDRP": (2.354, 0.394, 0.466, 0.163), "PathDNN": (3.257, 0.666, 0.336, 0.271),
        "Precily": (2.825, 0.400, 0.362, 0.109), "DRPreter": (2.473, 0.360, 0.443, 0.175),
        "DeepCoVDR": (2.754, 0.245, 0.387, 0.200), "DeepTTA": (2.322, 0.496, 0.502, 0.198),
        "CSG2A": (2.119, 0.397, 0.611, 0.140),
    },
    "disjoint": {
        "RF": (2.906, 0.520, 0.370, 0.138), "SVM": (2.685, 0.350, 0.450, 0.095),
        "GraphDRP": (2.844, 0.458, 0.356, 0.108), "PathDNN": (3.065, 0.471, 0.383, 0.128),
        "Precily": (2.765, 0.344, 0.426, 0.093), "DRPreter": (2.745, 0.393, 0.411, 0.148),
        "DeepCoVDR": (3.001, 0.423, 0.350, 0.139), "DeepTTA": (2.806, 0.512, 0.404, 0.125),
        "CSG2A": (2.442, 0.304, 0.577, 0.082),
    },
}
SCHEME_LABEL = {"mixed": "Mixed-set", "cell_blind": "Cell line-blind",
                "drug_blind": "Drug-blind", "disjoint": "Disjoint-set"}


def ttest_vs_constant(values: np.ndarray, target: float) -> float:
    """Two-sided one-sample t-test. The baselines publish only mean +/- sd, not folds."""
    from scipy import stats

    if len(values) < 2:
        return float("nan")
    return float(stats.ttest_1samp(values, target).pvalue)


def load_folds(run_dir: Path, pattern: str = "folds_*.csv") -> pd.DataFrame:
    files = sorted(glob.glob(str(run_dir / pattern)))
    if not files:
        raise SystemExit(f"no fold csvs matching {pattern} under {run_dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df.drop_duplicates(subset=["scheme", "fold"], keep="last")


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby("scheme")
              .agg(n_folds=("fold", "nunique"),
                   rmse_mean=("test_rmse", "mean"), rmse_std=("test_rmse", "std"),
                   pcc_mean=("test_pcc", "mean"), pcc_std=("test_pcc", "std"),
                   nrmse_mean=("test_nrmse", "mean"), y_std=("test_y_std", "mean"),
                   n_test=("n_test", "mean"))
              .reset_index())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", type=str, required=True)
    p.add_argument("--pattern", type=str, default="folds_*.csv")
    p.add_argument("--out_md", type=str, default=None)
    p.add_argument("--build_stats", type=str, default=None)
    p.add_argument("--label", type=str, default="FragVC-P")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    df = load_folds(run_dir, args.pattern)
    summ = summarise(df).set_index("scheme")

    lines = [f"# {args.label} on the CSG2A GDSC evaluation", ""]
    if args.build_stats and Path(args.build_stats).exists():
        st = json.load(open(args.build_stats))
        lines += [
            f"Dataset: **{st['n_pairs']:,} (cell line, drug) pairs** over {st['n_cells']} cell lines "
            f"and {st['n_drugs']} drugs; {st['landmark_genes_found']}/{st['landmark_genes_total']} "
            f"landmark genes resolved.",
            f"Target ln(IC50): mean {st['ln_ic50']['mean']:.3f}, sd **{st['ln_ic50']['std']:.3f}** "
            f"(CSG2A's published subset: mean {st['reference_csg2a_toy']['ln_ic50_mean']:.3f}, "
            f"sd {st['reference_csg2a_toy']['ln_ic50_std']:.3f}).",
            f"Basal expression: mean {st['expr_robustz']['mean']:.4f}, sd {st['expr_robustz']['std']:.4f} "
            f"(theirs: {st['reference_csg2a_toy']['expr_mean']:.4f} / "
            f"{st['reference_csg2a_toy']['expr_std']:.4f}).",
            "",
        ]

    for scheme in ("mixed", "cell_blind", "drug_blind", "disjoint"):
        if scheme not in summ.index:
            continue
        r = summ.loc[scheme]
        lines += [f"## {SCHEME_LABEL[scheme]}", "",
                  "| Model | RMSE (down) | PCC (up) |", "|---|---|---|"]
        for name, (rm, rs, pm, ps) in PUBLISHED[scheme].items():
            tag = f"{name} (published)"
            lines.append(f"| {tag} | {rm:.3f} ± {rs:.3f} | {pm:.3f} ± {ps:.3f} |")
        lines.append(f"| **{args.label} (ours, {int(r.n_folds)} folds)** | "
                     f"**{r.rmse_mean:.3f} ± {0 if np.isnan(r.rmse_std) else r.rmse_std:.3f}** | "
                     f"**{r.pcc_mean:.3f} ± {0 if np.isnan(r.pcc_std) else r.pcc_std:.3f}** |")
        best_rmse = min(v[0] for v in PUBLISHED[scheme].values())
        best_pcc = max(v[2] for v in PUBLISHED[scheme].values())
        # Only our per-fold values are available, so test our 10 folds against CSG2A's
        # published mean (one-sample t-test), not a paired test.
        sub = df[df.scheme == scheme]
        p_rmse = ttest_vs_constant(sub.test_rmse.to_numpy(), PUBLISHED[scheme]["CSG2A"][0])
        p_pcc = ttest_vs_constant(sub.test_pcc.to_numpy(), PUBLISHED[scheme]["CSG2A"][2])
        lines += ["",
                  f"vs CSG2A: RMSE {r.rmse_mean - PUBLISHED[scheme]['CSG2A'][0]:+.3f} (p={p_rmse:.3g}), "
                  f"PCC {r.pcc_mean - PUBLISHED[scheme]['CSG2A'][2]:+.3f} (p={p_pcc:.3g}). "
                  f"vs best published: RMSE {r.rmse_mean - best_rmse:+.3f}, PCC {r.pcc_mean - best_pcc:+.3f}.",
                  f"Normalised RMSE (RMSE / sd of fold targets): {r.nrmse_mean:.3f} "
                  f"(mean target sd {r.y_std:.3f}, mean test n {r.n_test:.0f}).", ""]

    md = "\n".join(lines)
    print(md)
    if args.out_md:
        Path(args.out_md).write_text(md)
        summ.to_csv(Path(args.out_md).with_suffix(".csv"))
        print(f"\n[written] {args.out_md}")


if __name__ == "__main__":
    main()
