"""Plot all-model ROC and precision-recall curves from GDSC2 OOF predictions."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

MODELS = ["SVM", "RF", "DeepTTA", "CSG2A", "FragVC-P"]
LABELS = {"CSG2A": "CSG²A"}
COLORS = {
    "SVM": "#E1F4F1",
    "RF": "#F8E6D4",
    "DeepTTA": "#BFCEEB",
    "CSG2A": "#9AB3B4",
    "FragVC-P": "#B399CC",
}
INK = "#22252A"
MUTED = "#6B7280"
GRID = "#E4E6EA"


def prediction_paths(root: Path) -> dict[str, Path]:
    """Canonical merged prediction files produced by the five Table 1 models."""
    return {
        "SVM": root / "svm.csv",
        "RF": root / "rf.csv",
        "DeepTTA": root / "deeptta.csv",
        "CSG2A": root / "csg2a.csv",
        "FragVC-P": root / "fragvc-p.csv",
    }


def table1_pcc(root: Path, scheme: str) -> dict[str, float]:
    """Read the same fold summaries used to draw fig_gdsc_table1.png."""
    sources = {
        "FragVC-P": root / "table1_v2/folds_*.csv",
        "CSG2A": root / "baselines/csg2a/folds_*.csv",
        "DeepTTA": root / "baselines/deeptta/folds_*.csv",
        "RF": root / "baselines/classical/folds_RF_*.csv",
        "SVM": root / "baselines/classical/folds_SVM_*.csv",
    }
    values = {}
    for model, pattern in sources.items():
        files = sorted(glob.glob(str(pattern)))
        if not files:
            raise FileNotFoundError(f"No Table 1 fold summaries for {model}: {pattern}")
        folds = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
        folds = folds.drop_duplicates(subset=["scheme", "fold"], keep="last")
        selected = folds.loc[folds.scheme == scheme, "test_pcc"]
        if len(selected) != 10:
            raise ValueError(f"Expected 10 {scheme} folds for {model}, found {len(selected)}")
        values[model] = float(selected.mean())
    return values


def load_curve_data(pred_path: Path, labels: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    predictions = pd.read_csv(pred_path)
    required = {"row_id", "predicted_ln_ic50"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"{pred_path} is missing columns: {sorted(missing)}")
    predictions = predictions[["row_id", "predicted_ln_ic50"]]
    if predictions.row_id.duplicated().any():
        raise ValueError(f"Duplicate row_id values in {pred_path}")
    frame = predictions.merge(labels, on="row_id", how="inner", validate="one_to_one")
    frame = frame[frame.sensitivity_call.isin(["sensitive", "resistant"])].copy()
    frame = frame.sort_values("row_id")
    y_true = (frame.sensitivity_call == "sensitive").astype(int).to_numpy()
    # Waterfall sensitivity is defined relative to a drug-specific cutoff. Subtracting
    # the prediction from that cutoff puts drugs with different intrinsic potency on a
    # common decision scale; comparing raw -LN_IC50 values across drugs is not valid.
    score = (frame.cutoff_ln_ic50 - frame.predicted_ln_ic50).to_numpy(dtype=float)
    return y_true, score


def style_axes(ax: plt.Axes, y_min: float = 0.0) -> None:
    # Leave a small frame around the mathematical endpoints, matching the reference:
    # x=0 and x=1 sit inside the plotting area instead of touching the spines.
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02 if y_min == 0 else y_min, 1.02)
    ax.set_xticks(np.linspace(0, 1, 6))
    if y_min == 0:
        y_ticks = np.linspace(0, 1, 6)
        ax.set_yticks(y_ticks)
        # Keep a single 0.0 at the shared origin: the x-axis owns that label.
        ax.set_yticklabels([""] + [f"{tick:.1f}" for tick in y_ticks[1:]])
    else:
        y_ticks = np.array([0.4, 0.6, 0.8, 1.0])
        ax.set_yticks(y_ticks)
        ax.set_yticklabels([f"{tick:.1f}" for tick in y_ticks])
    ax.tick_params(colors=MUTED, length=0, labelbottom=True, labelleft=True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("downstream/drp/result/gdsc_table1"))
    parser.add_argument("--predictions-root", type=Path,
                        default=Path("downstream/drp/result/gdsc_table1/oof_drug_blind_all_models"))
    parser.add_argument("--scheme", choices=["mixed", "cell_blind", "drug_blind", "disjoint"],
                        default="drug_blind")
    parser.add_argument("--labels", type=Path,
                        default=Path("downstream/drp/result/gdsc_table1/gdsc2_waterfall_labels.csv"))
    parser.add_argument("--cutoffs", type=Path,
                        default=Path("downstream/drp/result/gdsc_table1/gdsc2_waterfall_cutoffs.csv"))
    parser.add_argument("--roc-out", type=Path,
                        default=Path("downstream/drp/result/figures/fig_gdsc_roc.png"))
    parser.add_argument("--pr-out", type=Path,
                        default=Path("downstream/drp/result/figures/fig_gdsc_pr.png"))
    parser.add_argument("--metrics-out", type=Path,
                        default=Path("downstream/drp/result/figures/fig_gdsc_roc_pr.json"))
    args = parser.parse_args()

    labels = pd.read_csv(args.labels, usecols=["row_id", "drug_name", "sensitivity_call"])
    cutoffs = pd.read_csv(args.cutoffs, usecols=["drug_name", "cutoff_ln_ic50"])
    labels = labels.merge(cutoffs, on="drug_name", how="left", validate="many_to_one")
    if labels.cutoff_ln_ic50.isna().any():
        raise ValueError("Some labelled rows have no drug-specific waterfall cutoff")
    pcc = table1_pcc(args.root, args.scheme)
    curves = {}
    reference_y = None
    for model, path in prediction_paths(args.predictions_root).items():
        y_true, score = load_curve_data(path, labels)
        if reference_y is None:
            reference_y = y_true
        elif not np.array_equal(y_true, reference_y):
            raise ValueError(f"The labelled evaluation rows differ for {model}")
        fpr, tpr, _ = roc_curve(y_true, score)
        precision, recall, _ = precision_recall_curve(y_true, score)
        curves[model] = {
            "fpr": fpr,
            "tpr": tpr,
            "precision": precision,
            "recall": recall,
            "roc_auc": float(roc_auc_score(y_true, score)),
            "aupr": float(average_precision_score(y_true, score)),
            "table1_pcc": pcc[model],
        }

    fig, ax = plt.subplots(figsize=(5.25, 4.35))
    for model in MODELS:
        result = curves[model]
        label = f"{LABELS.get(model, model)} (AUC={result['roc_auc']:.3f})"
        ax.plot(result["fpr"], result["tpr"], color=COLORS[model], linewidth=2.0, label=label)
    ax.plot([0, 1], [0, 1], "--", color=GRID, linewidth=1.0)
    ax.set_xlabel("False Positive Rate (1-Specificity)", color=INK)
    ax.set_ylabel("True Positive Rate (Sensitivity)", color=INK)
    ax.legend(frameon=False, loc="lower right", fontsize=7.7, handlelength=2.2)
    style_axes(ax)
    fig.tight_layout(pad=0.8)
    args.roc_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.roc_out, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.25, 4.35))
    for model in MODELS:
        result = curves[model]
        label = f"{LABELS.get(model, model)} (auPR={result['aupr']:.3f})"
        ax.plot(result["recall"], result["precision"], color=COLORS[model], linewidth=2.0, label=label)
    ax.set_xlabel("Recall", color=INK)
    ax.set_ylabel("Precision", color=INK)
    ax.legend(frameon=False, loc="lower left", fontsize=7.7, handlelength=2.2)
    style_axes(ax, y_min=float(reference_y.mean()) - 0.05)
    fig.tight_layout(pad=0.8)
    fig.savefig(args.pr_out, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "scheme": args.scheme,
        "n": int(len(reference_y)),
        "n_sensitive": int(reference_y.sum()),
        "n_resistant": int(len(reference_y) - reference_y.sum()),
        "models": {
            model: {key: value for key, value in curves[model].items()
                    if key in {"roc_auc", "aupr", "table1_pcc"}}
            for model in MODELS
        },
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({**metrics, "roc": str(args.roc_out), "pr": str(args.pr_out)}, indent=2))


if __name__ == "__main__":
    main()
