"""Plot predicted responses for the most and least effective drugs in missing GDSC pairs.

This reproduces the semantics of DeepCDR Figure 2E: missing cell-drug interactions are
grouped by drug, ranked by mean predicted LN(IC50), and the ten highest and ten lowest
drug distributions are shown as violins. Lower LN(IC50) indicates greater sensitivity.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK = "#22252A"
MUTED = "#6B7280"
COUNT_COLOR = "#9AA3B2"
GRID = "#E4E6EA"
HIGH_COLOR = "#BFCEEB"
LOW_COLOR = "#E8B8C0"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path,
                        default=Path("downstream/drp/result/gdsc_table1/missing_predictions_fragvc_p.csv"))
    parser.add_argument("--out", type=Path,
                        default=Path("downstream/drp/result/figures/fig_gdsc_missing_ic50.png"))
    parser.add_argument("--summary-out", type=Path,
                        default=Path("downstream/drp/result/figures/fig_gdsc_missing_ic50.csv"))
    parser.add_argument("--metrics-out", type=Path,
                        default=Path("downstream/drp/result/figures/fig_gdsc_missing_ic50.json"))
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--min-missing", type=int, default=30,
                        help="minimum missing cell-line predictions required per drug")
    args = parser.parse_args()

    frame = pd.read_csv(args.predictions)
    required = {"model_id", "drug_name", "predicted_ln_ic50"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    if frame[["model_id", "drug_name"]].duplicated().any():
        raise ValueError("Duplicate missing cell-drug predictions")

    summary = (frame.groupby("drug_name", as_index=False)
               .agg(mean_predicted_ln_ic50=("predicted_ln_ic50", "mean"),
                    median_predicted_ln_ic50=("predicted_ln_ic50", "median"),
                    n_missing=("predicted_ln_ic50", "size")))
    eligible = summary.loc[summary.n_missing >= args.min_missing].copy()
    if len(eligible) < 2 * args.top_n:
        raise ValueError(f"Only {len(eligible)} drugs have at least {args.min_missing} predictions")
    high = eligible.nlargest(args.top_n, "mean_predicted_ln_ic50")
    low = eligible.nsmallest(args.top_n, "mean_predicted_ln_ic50").sort_values(
        "mean_predicted_ln_ic50", ascending=False
    )
    selected = pd.concat([high.assign(group="Higher predicted LN(IC50)"),
                          low.assign(group="Lower predicted LN(IC50)")], ignore_index=True)
    selected.to_csv(args.summary_out, index=False)

    high_names = high.drug_name.tolist()
    low_names = low.drug_name.tolist()
    gap = 1.4
    high_x = np.arange(len(high_names), dtype=float)
    low_x = np.arange(len(low_names), dtype=float) + len(high_names) + gap

    fig, ax = plt.subplots(figsize=(9.2, 4.15))
    for names, positions, color in ((high_names, high_x, HIGH_COLOR),
                                    (low_names, low_x, LOW_COLOR)):
        values = [frame.loc[frame.drug_name == name, "predicted_ln_ic50"].to_numpy()
                  for name in names]
        violin = ax.violinplot(values, positions=positions, widths=0.72,
                               showmeans=False, showmedians=True, showextrema=False,
                               points=160)
        for body in violin["bodies"]:
            body.set_facecolor(color)
            body.set_edgecolor("white")
            body.set_alpha(0.92)
            body.set_linewidth(0.5)
        violin["cmedians"].set_color(INK)
        violin["cmedians"].set_linewidth(0.8)

    ax.set_ylim(-10, 10)

    counts = summary.set_index("drug_name")["n_missing"]
    for name, position in zip(high_names, high_x):
        ax.text(position, -8.45, str(int(counts[name])), ha="center", va="center",
                fontsize=6.8, color=COUNT_COLOR)
    for name, position in zip(low_names, low_x):
        ax.text(position, 7.15, str(int(counts[name])), ha="center", va="center",
                fontsize=6.8, color=COUNT_COLOR)

    labels = high_names + low_names
    ax.set_xticks(np.concatenate([high_x, low_x]))
    ax.set_xticklabels(labels, rotation=52, ha="right", fontsize=7.6, color=INK)
    ax.set_ylabel("Predicted LN(IC50)", fontsize=10.5, color=INK)
    ax.tick_params(axis="y", colors=MUTED, labelsize=8.5, length=0)
    ax.tick_params(axis="x", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    fig.tight_layout(pad=0.8)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "n_missing_pairs": int(len(frame)),
        "n_drugs": int(frame.drug_name.nunique()),
        "top_n_each_tail": args.top_n,
        "min_missing_per_drug": args.min_missing,
        "n_eligible_drugs": int(len(eligible)),
        "high_ln_ic50_drugs": high_names,
        "low_ln_ic50_drugs": low_names,
    }
    args.metrics_out.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({**metrics, "figure": str(args.out)}, indent=2))


if __name__ == "__main__":
    main()
