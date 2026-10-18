"""Plot GDSC, NCI-60 and PRISM ROC curves on one panel."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gdsc",
        type=Path,
        default=Path("downstream/drp/result/gdsc_table1/oof_drug_blind_all_models/fragvc-p.csv"),
    )
    parser.add_argument(
        "--gdsc-labels",
        type=Path,
        default=Path("downstream/drp/result/gdsc_table1/gdsc2_waterfall_labels.csv"),
    )
    parser.add_argument(
        "--gdsc-cutoffs",
        type=Path,
        default=Path("downstream/drp/result/gdsc_table1/gdsc2_waterfall_cutoffs.csv"),
    )
    parser.add_argument("--nci60", type=Path, required=True)
    parser.add_argument("--prism", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("downstream/drp/result/figures/fig_nci60_prism_roc.png"))
    args = parser.parse_args()

    gdsc_pred = pd.read_csv(args.gdsc, usecols=["row_id", "predicted_ln_ic50"])
    gdsc_labels = pd.read_csv(
        args.gdsc_labels, usecols=["row_id", "drug_name", "sensitivity_call"]
    )
    gdsc_cutoffs = pd.read_csv(
        args.gdsc_cutoffs, usecols=["drug_name", "cutoff_ln_ic50"]
    )
    gdsc = gdsc_pred.merge(gdsc_labels, on="row_id", validate="one_to_one")
    gdsc = gdsc.merge(gdsc_cutoffs, on="drug_name", validate="many_to_one")
    gdsc = gdsc[gdsc.sensitivity_call.isin(["sensitive", "resistant"])].copy()
    gdsc["label"] = (gdsc.sensitivity_call == "sensitive").astype(int)
    gdsc["sensitivity_score"] = gdsc.cutoff_ln_ic50 - gdsc.predicted_ln_ic50

    nci60 = pd.read_csv(args.nci60, usecols=["label", "sensitivity_score"])
    prism = pd.read_csv(args.prism, usecols=["label", "sensitivity_score"])
    specs = [
        ("GDSC", gdsc, "#E18B87"),
        ("NCI-60", nci60, "#B399CC"),
        ("PRISM", prism, "#58BCC2"),
    ]
    fig, ax = plt.subplots(figsize=(5.2, 4.25), dpi=300)
    curve_rows, summaries = [], []
    for name, data, color in specs:
        fpr, tpr, thresholds = roc_curve(data["label"], data["sensitivity_score"])
        auc = float(roc_auc_score(data["label"], data["sensitivity_score"]))
        ax.plot(fpr, tpr, color=color, lw=2.25, label=f"{name} (AUC={auc:.3f}, n={len(data)})")
        curve_rows.extend(
            {"dataset": name, "fpr": float(x), "tpr": float(y), "threshold": float(t)}
            for x, y, t in zip(fpr, tpr, thresholds)
        )
        summaries.append({"dataset": name, "auc": auc, "n": int(len(data))})

    ax.plot([0, 1], [0, 1], color="#C7C7C7", lw=1.0, ls=(0, (2, 2)), zorder=0)
    ax.set_xlim(-0.025, 1.025)
    ax.set_ylim(-0.025, 1.025)
    ax.set_xlabel("False positive rate", fontsize=12)
    ax.set_ylabel("True positive rate", fontsize=12)
    y_ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(["" if abs(tick) < 1e-12 else f"{tick:.1f}" for tick in y_ticks])
    ax.tick_params(labelsize=10)
    for spine in ax.spines.values():
        spine.set_color("#777777")
        spine.set_linewidth(0.8)
    ax.legend(loc="lower right", frameon=False, fontsize=9.5, handlelength=1.8)
    fig.tight_layout(pad=0.8)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    pd.DataFrame(curve_rows).to_csv(args.out.with_suffix(".csv"), index=False)
    args.out.with_suffix(".json").write_text(json.dumps(summaries, indent=2) + "\n")
    print(json.dumps(summaries, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
