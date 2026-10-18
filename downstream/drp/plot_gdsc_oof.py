"""Observed-versus-predicted GDSC ln(IC50) from ten-fold out-of-fold predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

INK = "#22252A"
INK_MUTED = "#6B7280"
GRID = "#E4E6EA"


def load_oof(pred_dir: Path, scheme: str) -> pd.DataFrame:
    files = sorted(pred_dir.glob(f"predictions_{scheme}_fold*.csv"))
    if len(files) != 10:
        raise ValueError(f"expected 10 {scheme} prediction files, found {len(files)}")
    frame = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    if frame["row_id"].duplicated().any():
        raise ValueError("out-of-fold predictions contain duplicate row_id values")
    if len(frame) != frame["row_id"].max() + 1 or frame["row_id"].min() != 0:
        raise ValueError("out-of-fold predictions do not cover every dataset row exactly once")
    return frame.sort_values("row_id").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", type=Path, required=True)
    parser.add_argument("--scheme", default="mixed")
    parser.add_argument("--out", type=Path,
                        default=Path("downstream/drp/result/figures/fig_gdsc_oof_scatter.png"))
    parser.add_argument("--merged_out", type=Path,
                        default=Path("downstream/drp/result/gdsc_table1/oof_mixed_predictions.csv"))
    args = parser.parse_args()

    frame = load_oof(args.pred_dir, args.scheme)
    observed = frame["observed_ln_ic50"].to_numpy(dtype=float)
    predicted = frame["predicted_ln_ic50"].to_numpy(dtype=float)
    absolute_error = np.abs(predicted - observed)
    metrics = {
        "scheme": args.scheme,
        "n": int(len(frame)),
        "rmse": float(np.sqrt(np.mean((predicted - observed) ** 2))),
        "mae": float(np.mean(absolute_error)),
        "pcc": float(np.corrcoef(observed, predicted)[0, 1]),
        "spearman": float(spearmanr(observed, predicted).statistic),
    }

    order = np.argsort(absolute_error)
    observed_plot = observed[order]
    predicted_plot = predicted[order]
    error_plot = absolute_error[order]
    lo = float(min(observed.min(), predicted.min()))
    hi = float(max(observed.max(), predicted.max()))
    margin = 0.03 * (hi - lo)
    limits = (lo - margin, hi + margin)

    fig, ax = plt.subplots(figsize=(5.3, 4.6))
    scatter = ax.scatter(
        observed_plot, predicted_plot, c=error_plot, cmap="coolwarm",
        vmin=0.0, vmax=float(absolute_error.max()), s=5, alpha=0.62,
        linewidths=0, rasterized=True, zorder=2,
    )
    ax.plot(limits, limits, linestyle="--", color=INK, linewidth=1.0, zorder=3)
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Observed ln(IC50)", fontsize=10, color=INK)
    ax.set_ylabel("Predicted ln(IC50)", fontsize=10, color=INK)
    ax.text(
        0.04, 0.96,
        f"PCC = {metrics['pcc']:.3f}\nRMSE = {metrics['rmse']:.3f}\nn = {metrics['n']:,}",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=INK,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white",
              "edgecolor": GRID, "alpha": 0.92},
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=8.5, length=0)
    colorbar = fig.colorbar(scatter, ax=ax, fraction=0.047, pad=0.035)
    colorbar.set_label("Absolute error", fontsize=9, color=INK)
    colorbar.ax.tick_params(colors=INK_MUTED, labelsize=8)
    colorbar.outline.set_edgecolor(GRID)
    fig.tight_layout(pad=0.8)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.merged_out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.merged_out, index=False)
    fig.savefig(args.out, dpi=300, facecolor="white", bbox_inches="tight")
    metrics_path = args.out.with_suffix(".json")
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({**metrics, "figure": str(args.out),
                      "predictions": str(args.merged_out)}, indent=2))


if __name__ == "__main__":
    main()
