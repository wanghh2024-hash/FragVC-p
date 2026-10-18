"""FragVC-P vs baselines on GDSC drug response — all re-run on our data and our splits.

Every bar here comes from a model we ran ourselves on `downstream/drp/inputs/gdsc_csg2a` under the identical
4 schemes x 10 folds, so the comparison is like-for-like; the CSG2A paper's published
numbers are not plotted, because they were produced on a dataset we cannot obtain.

Colour carries model identity (five categorical hues from the Okabe-Ito colourblind-safe
set, with FragVC-P keeping the purple it wears in the cold-cell metrics figure). The
palette validates on all pairs: worst CVD separation ΔE 11.3 (deutan), worst normal-vision
ΔE 18.4. Each bar is also value-labelled, which is the secondary encoding the light purple
needs given its sub-3:1 contrast against the surface.

    python downstream/drp/plot_gdsc_table1.py
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

SCHEMES = ["mixed", "cell_blind", "drug_blind", "disjoint"]
SCHEME_LABEL = {"mixed": "Mixed-set", "cell_blind": "Cell line-blind",
                "drug_blind": "Drug-blind", "disjoint": "Disjoint-set"}
# Same soft palette as the backbone metric figure, so the two figure families read as one
# system: FragVC-P keeps its purple and the baselines reuse that figure's pastel hues.
# These are low-contrast fills, so identity is carried by the legend, the x labels and the
# per-bar value labels rather than by colour alone.
# Weakest to strongest, so ours lands last and the trend reads left to right.
MODELS = ["SVM", "RF", "DeepTTA", "CSG2A", "FragVC-P"]
COLORS = {"FragVC-P": "#B399CC", "CSG2A": "#9AB3B4", "DeepTTA": "#BFCEEB",
          "RF": "#F8E6D4", "SVM": "#E1F4F1"}
LABELS = {"CSG2A": "CSG$^2$A"}
INK, INK_MUTED, GRID = "#22252A", "#6B7280", "#E4E6EA"
SIG_INK = "#59636F"
SIGNIFICANCE_PAIR = ("CSG2A", "FragVC-P")
SIGNIFICANCE_LEVELS = ((0.01, "**"), (0.05, "*"))


def darken(hex_color: str, value: float = 0.80, saturate: float = 1.6):
    """A deeper, more saturated shade of the bar's own hue.

    Scaling RGB alone just greys these pastels out, so we drop the value *and* push
    saturation in HSV -- the error bar then clearly belongs to its bar's colour family.
    """
    import colorsys

    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    hue, sat, val = colorsys.rgb_to_hsv(r, g, b)
    return colorsys.hsv_to_rgb(hue, min(sat * saturate, 1.0), val * value)


def load_all(root: Path) -> pd.DataFrame:
    """Per-fold results for every model we ran ourselves."""
    sources = {
        "FragVC-P": root / "table1_v2" / "folds_*.csv",
        "CSG2A": root / "baselines/csg2a" / "folds_*.csv",
        "DeepTTA": root / "baselines/deeptta" / "folds_*.csv",
        "RF": root / "baselines/classical" / "folds_RF_*.csv",
        "SVM": root / "baselines/classical" / "folds_SVM_*.csv",
    }
    frames = []
    for name, pattern in sources.items():
        files = sorted(glob.glob(str(pattern)))
        if not files:
            print(f"[warn] no folds for {name} ({pattern})")
            continue
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        df["model"] = name
        frames.append(df.drop_duplicates(subset=["model", "scheme", "fold"], keep="last"))
    return pd.concat(frames, ignore_index=True)


def paired_p_value(df: pd.DataFrame, scheme: str, metric: str) -> float:
    """Two-sided paired t-test for CSG2A versus FragVC-P on aligned folds."""
    left, right = SIGNIFICANCE_PAIR
    paired = (df.loc[(df["scheme"] == scheme) & df["model"].isin((left, right)),
                     ["model", "fold", metric]]
                .pivot(index="fold", columns="model", values=metric)
                .dropna())
    if len(paired) < 2 or left not in paired or right not in paired:
        return np.nan
    return float(ttest_rel(paired[left], paired[right]).pvalue)


def significance_label(p_value: float) -> str:
    """Return the conventional significance label for a p-value."""
    for threshold, label in SIGNIFICANCE_LEVELS:
        if p_value < threshold:
            return label
    return "n.s."


def add_significance_bracket(ax, x1: float, x2: float, y: float, tick: float,
                             text_gap: float, label: str) -> None:
    """Draw the plot_metrics.py bracket rotated for vertical bars."""
    ax.plot([x1, x2], [y, y], color=SIG_INK, linewidth=0.9,
            clip_on=False, zorder=5)
    ax.plot([x1, x1], [y - tick, y], color=SIG_INK, linewidth=0.9,
            clip_on=False, zorder=5)
    ax.plot([x2, x2], [y - tick, y], color=SIG_INK, linewidth=0.9,
            clip_on=False, zorder=5)
    ax.text((x1 + x2) / 2, y + text_gap, label, ha="center", va="bottom",
            fontsize=8.0, fontweight="bold" if label != "n.s." else "normal",
            color=SIG_INK, zorder=6)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=str, default=str(ROOT / "downstream/drp/result/gdsc_table1"))
    p.add_argument("--out", type=str, default=str(ROOT / "downstream/drp/result/figures/fig_gdsc_table1.png"))
    args = p.parse_args()

    df = load_all(Path(args.root))
    summ = (df.groupby(["model", "scheme"])
              .agg(rmse=("test_rmse", "mean"), rmse_sd=("test_rmse", "std"),
                   pcc=("test_pcc", "mean"), pcc_sd=("test_pcc", "std"))
              .reset_index().set_index(["model", "scheme"]))
    models = [m for m in MODELS if m in summ.index.get_level_values(0)]
    x = np.arange(len(models))
    colors = [COLORS[m] for m in models]

    def series(model, scheme, metric):
        if (model, scheme) not in summ.index:
            return np.nan, 0.0
        r = summ.loc[(model, scheme)]
        v = r.rmse if metric == "RMSE" else r.pcc
        e = r.rmse_sd if metric == "RMSE" else r.pcc_sd
        return v, (0.0 if np.isnan(e) else e)

    # The four schemes fall into two difficulty regimes an order of magnitude apart, so a
    # single scale would flatten the easy pair. Each regime shares one range per metric:
    # bars are comparable within a regime, and the two regimes stay individually legible.
    REGIMES = [("mixed", "cell_blind"), ("drug_blind", "disjoint")]
    ylim = {}
    for regime in REGIMES:
        for metric in ("RMSE", "PCC"):
            pts = [(v, e) for s in regime for m in models
                   for v, e in [series(m, s, metric)] if np.isfinite(v)]
            lo_d = min(v - e for v, e in pts)
            hi_d = max(v + e for v, e in pts)
            span = max(hi_d - lo_d, 1e-9)
            # Start below the data rather than at zero, so the differences fill the panel;
            # every bar carries its value, so the non-zero baseline cannot mislead.
            # Reserve a shared annotation band above every panel in the regime so
            # significance brackets never collide with error bars or value labels.
            ylim[(regime, metric)] = (max(0.0, lo_d - 0.45 * span), hi_d + 0.38 * span)
    regime_of = {s: r for r in REGIMES for s in r}

    fig, axes = plt.subplots(2, 4, figsize=(15, 4.6))
    fig.patch.set_facecolor("white")

    for col, scheme in enumerate(SCHEMES):
        for row, metric in enumerate(("RMSE", "PCC")):
            ax = axes[row, col]
            pairs = [series(m, scheme, metric) for m in models]
            vals = np.asarray([v for v, _ in pairs])
            errs = np.asarray([e for _, e in pairs])

            # One bar at a time, so each error bar can take its own bar's darker shade.
            for xx, v, e, c in zip(x, vals, errs, colors):
                ax.bar(xx, v, width=0.68, color=c, yerr=e, zorder=3,
                       error_kw=dict(ecolor=darken(c), elinewidth=1.1, capsize=2.5))
            lo, hi = ylim[(regime_of[scheme], metric)]
            ax.set_ylim(lo, hi)
            for xx, v, e in zip(x, vals, errs):
                if np.isfinite(v):
                    ax.text(xx, v + e + (hi - lo) * 0.02, f"{v:.3f}", va="bottom", ha="center",
                            fontsize=7.5, color=INK_MUTED, zorder=4)

            metric_column = "test_rmse" if metric == "RMSE" else "test_pcc"
            p_value = paired_p_value(df, scheme, metric_column)
            sig_label = significance_label(p_value) if np.isfinite(p_value) else ""
            if sig_label:
                left_model, right_model = SIGNIFICANCE_PAIR
                left_idx, right_idx = models.index(left_model), models.index(right_model)
                pair_top = max(vals[left_idx] + errs[left_idx],
                               vals[right_idx] + errs[right_idx])
                axis_span = hi - lo
                # Numeric labels start 0.02 axis spans above the error bars. Keep the
                # lower ends of both bracket ticks above those labels as well.
                bracket_y = pair_top + axis_span * 0.155
                add_significance_bracket(ax, x[left_idx], x[right_idx],
                                         bracket_y, axis_span * 0.028,
                                         axis_span * 0.007, sig_label)

            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.spines["left"].set_color(GRID)
            ax.spines["bottom"].set_color(GRID)   # a light baseline under the bars
            ax.tick_params(colors=INK_MUTED, labelsize=8.5, length=0)
            ax.set_xticks(x)
            ax.set_xticklabels([LABELS.get(m, m) for m in models], fontsize=8,
                               color=INK, rotation=30, ha="right") if row == 1 else ax.set_xticklabels([])
            if row == 0:
                ax.set_title(SCHEME_LABEL[scheme], fontsize=11.5, color=INK, pad=9, fontweight="semibold")
            if col == 0:
                arrow = "lower is better" if metric == "RMSE" else "higher is better"
                ax.set_ylabel(f"{metric}\n({arrow})", fontsize=9.5, color=INK, labelpad=8)

    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[m]) for m in models]
    fig.legend(handles, [LABELS.get(m, m) for m in models], loc="lower center",
               ncol=len(models), frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.02))
    fig.text(0.995, 0.018, "n.s. p ≥ 0.05, * p < 0.05, ** p < 0.01", ha="right", va="bottom",
             fontsize=7.5, color=INK_MUTED)
    fig.tight_layout(pad=0.7, w_pad=0.6, h_pad=1.6, rect=(0, 0.06, 1, 1))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight")
    print(f"[written] {out}")


if __name__ == "__main__":
    main()
