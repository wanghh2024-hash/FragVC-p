"""Draw the MoA distribution figure.

The baseline model inputs remain on their existing aligned rows.  FragVC-P
can be supplied from a separate prediction file so that its result can be
updated without rewriting the other model inputs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LANDMARK = ROOT / "data" / "LINCS2020" / "landmark_geneinfo.csv"
MOA_ROOT = ROOT / "vision" / "data" / "moa"
PREDICTION_ROOT = MOA_ROOT / "predictions"
MODELS = [
    ("mlp", "MLP_KPGT"),
    ("deepce", "DeepCE"),
    ("ciger", "CIGER"),
    ("transigen", "TranSiGen"),
    ("reference", "Reference model"),
    ("fragvcp", "FragVC-P"),
]
COLORS = {
    "Ground truth": "#B3B3B3",
    "MLP_KPGT": "#4DBBD5",
    "DeepCE": "#F39B7F",
    "CIGER": "#8491B4",
    "TranSiGen": "#00A087",
    "Reference model": "#3C5488",
    "FragVC-P": "#E64B35",
}
MOA_TITLE = {"plk": "PLK inhibitor", "hsp90": "HSP90 inhibitor"}


def _load_cold_drug(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing cold-drug OOF file: {path}")
    raw = np.load(path, allow_pickle=False)
    required = {"delta_pred", "delta_true", "dataset_index", "fold", "split"}
    missing = required.difference(raw.files)
    if missing:
        raise ValueError(f"{path} lacks required strict fields: {sorted(missing)}")
    if set(raw["split"].astype(str)) != {"cold_drug"}:
        raise ValueError(f"{path} is not tagged cold_drug")
    folds = set(np.unique(raw["fold"]).tolist())
    if folds != set(range(5)):
        raise ValueError(f"{path} does not contain all five held-out folds: {sorted(folds)}")
    indices = raw["dataset_index"].astype(np.int64)
    if len(indices) != len(np.unique(indices)):
        raise ValueError(f"{path} repeats held-out H5 rows")
    return {key: raw[key] for key in raw.files}


def _load_fragvcp(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing FragVC-P MoA file: {path}")
    raw = np.load(path, allow_pickle=False)
    required = {"delta_pred", "delta_true"}
    missing = required.difference(raw.files)
    if missing:
        raise ValueError(f"{path} lacks required fields: {sorted(missing)}")
    if raw["delta_pred"].shape != raw["delta_true"].shape:
        raise ValueError(f"{path} has mismatched prediction/truth shapes")
    return {key: raw[key] for key in raw.files}


def _aligned(moa: str, prediction_root: Path, fragvcp_npz: Path | None = None):
    loaded = {
        label: _load_cold_drug(prediction_root / "cold_drug" / key / f"{moa}_{key}.npz")
        for key, label in MODELS
        if label != "FragVC-P"
    }
    reference = set(loaded["MLP_KPGT"]["dataset_index"].astype(int))
    if not reference:
        raise ValueError(f"{moa}: no held-out signatures")
    for label, data in loaded.items():
        current = set(data["dataset_index"].astype(int))
        if current != reference:
            raise ValueError(f"{moa}: {label} is not on the same held-out rows")

    ordered = np.asarray(sorted(reference), dtype=np.int64)
    truth = None
    predictions = {}
    folds = None
    for label, data in loaded.items():
        positions = {int(index): i for i, index in enumerate(data["dataset_index"])}
        rows = np.asarray([positions[int(index)] for index in ordered], dtype=int)
        current_truth = data["delta_true"][rows].astype(np.float32)
        if truth is None:
            truth = current_truth
            folds = data["fold"][rows]
        elif not np.allclose(current_truth, truth, rtol=0, atol=1e-5):
            raise ValueError(f"{moa}: ground-truth delta differs for {label}")
        predictions[label] = data["delta_pred"][rows].astype(np.float32)
    fragvcp_path = fragvcp_npz or (
        prediction_root / "fragvcp" / f"{moa}_fragvcp.npz"
    )
    fragvcp = _load_fragvcp(fragvcp_path)
    predictions["FragVC-P"] = fragvcp["delta_pred"].astype(np.float32)
    return predictions, truth, ordered, folds


def _top_genes(truth: np.ndarray, top_n: int) -> np.ndarray:
    top = np.argsort(truth.var(axis=0))[::-1][:top_n]
    return top[np.argsort(np.median(truth[:, top], axis=0))[::-1]]


def _plot_panel(ax, moa: str, predictions, truth, symbols, indices, top_n: int,
                rng: np.random.Generator) -> None:
    top = _top_genes(truth, top_n)
    series = {"Ground truth": truth, **predictions}
    labels = list(series)
    width = 0.86 / len(labels)
    whisker_percentiles = [10, 90]
    caps = np.stack([
        np.percentile(series[label][:, top], whisker_percentiles, axis=0)
        for label in labels
    ])
    low, high = float(caps[:, 0, :].min()), float(caps[:, 1, :].max())
    pad = max((high - low) * 0.10, 1e-4)

    for gene_position, gene_index in enumerate(top):
        for model_position, label in enumerate(labels):
            values = series[label][:, gene_index]
            position = gene_position + (model_position - (len(labels) - 1) / 2) * width
            box = ax.boxplot(
                values,
                positions=[position],
                widths=width * 0.90,
                patch_artist=True,
                showfliers=False,
                whis=whisker_percentiles,
                manage_ticks=False,
            )
            for part in box["boxes"]:
                part.set(facecolor=COLORS[label], edgecolor="#444444", linewidth=0.55)
            for part in box["medians"]:
                part.set(color="#222222", linewidth=0.85)
            for part in [*box["whiskers"], *box["caps"]]:
                part.set(color="#777777", linewidth=0.55)

            q10, q90 = np.percentile(values, whisker_percentiles)
            span = max(q90 - q10, 1e-8)
            outliers = values[(values < q10) | (values > q90)]
            outliers = outliers[(outliers >= q10 - 1.5 * span) &
                                (outliers <= q90 + 1.5 * span)]
            if outliers.size > 8:
                outliers = rng.choice(outliers, 8, replace=False)
            ax.scatter(
                np.full(outliers.shape, position), outliers,
                s=5.0, facecolors="#9A9A9A", edgecolors="#9A9A9A",
                linewidths=0.2, alpha=0.60, zorder=4,
            )
    ax.axhline(0.0, color="#999999", linewidth=0.65, linestyle="--", zorder=0)
    ax.set_ylim(low - pad, high + pad)
    ax.set_xlim(-0.7, top_n - 0.3)
    ax.set_xticks(range(top_n))
    ax.set_xticklabels([symbols[index] for index in top], rotation=45, ha="right", fontsize=9.5)
    ax.set_ylabel(r"$x_{\mathrm{deg}}$ ($\Delta$, predicted $-$ baseline)", fontsize=10.5)
    ax.set_title(
        f"Per-gene $x_{{\\mathrm{{deg}}}}$ of top-{top_n} HVGs — {MOA_TITLE[moa]} "
        f"(N = {len(indices)} signatures)",
        fontsize=12.5, fontweight="bold", pad=7,
    )
    for spine in ax.spines.values():
        spine.set_linewidth(0.85)


def draw_figure(
    prediction_root: Path,
    out_dir: Path,
    top_n: int = 10,
    fragvcp_npz: Path | None = None,
) -> None:
    symbols = pd.read_csv(LANDMARK)["gene_symbol"].astype(str).str.upper().tolist()
    loaded = {
        moa: _aligned(moa, prediction_root, fragvcp_npz=fragvcp_npz)
        for moa in ("plk", "hsp90")
    }
    if any(len(truth.shape) != 2 or truth.shape[1] != len(symbols)
           for _pred, truth, _idx, _fold in loaded.values()):
        raise ValueError("landmark gene count does not match prediction width")

    fig, axes = plt.subplots(2, 1, figsize=(14.83, 7.72), sharex=False,
                             gridspec_kw={"hspace": 0.48})
    rng = np.random.default_rng(0)
    for ax, moa in zip(axes, ("plk", "hsp90")):
        predictions, truth, indices, _folds = loaded[moa]
        _plot_panel(ax, moa, predictions, truth, symbols, indices, top_n, rng)

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=COLORS[label], edgecolor="#444444", label=label)
               for label in ["Ground truth", *(label for _, label in MODELS)]]
    fig.legend(handles=handles, frameon=False, fontsize=9.2, ncol=7,
               loc="lower center", bbox_to_anchor=(0.5, 0.005), handlelength=1.35,
               columnspacing=1.0, handletextpad=0.35)
    fig.text(0.015, 0.985, "b.", fontsize=13, fontweight="bold", va="top")
    fig.subplots_adjust(left=0.075, right=0.995, top=0.95, bottom=0.15)

    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / "fig_moa.png"
    fig.savefig(output, dpi=600)
    plt.close(fig)
    print(f"wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction_root", default=str(PREDICTION_ROOT))
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--top_n", type=int, default=10)
    parser.add_argument(
        "--fragvcp_npz",
        default=None,
        help="Optional updated FragVC-P NPZ; defaults to vision/data/moa/predictions/fragvcp.",
    )
    args = parser.parse_args()
    output = Path(args.out_dir) if args.out_dir else MOA_ROOT
    draw_figure(
        Path(args.prediction_root),
        output,
        args.top_n,
        fragvcp_npz=Path(args.fragvcp_npz) if args.fragvcp_npz else None,
    )


if __name__ == "__main__":
    main()
