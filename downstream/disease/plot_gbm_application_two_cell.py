#!/usr/bin/env python
"""Create compact GBM application panels a and b."""

from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RED = "#E74632"
TEAL = "#0C9E84"
BLUE = "#3A78A8"
INK = "#202124"


def panel_title(ax, text):
    ax.set_title(text, fontsize=10.5, fontweight="bold", pad=13, color=INK)


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.tick_params(width=0.75, length=3, colors=INK)


def metrics(ax, m1, m2):
    all_matched = pd.concat([m1, m2], ignore_index=True)
    grouped = all_matched.groupby("drug_name")
    sensitive = grouped.sensitive.max().astype(bool)
    n_sensitive = int(sensitive.sum())
    values = []
    for metric in ["rank_reversal", "rank_discordance_top200", "rank_reversal_all", "rank_discordance"]:
        selected = grouped[metric].apply(lambda ranks: (ranks <= 100).any())
        n_selected = int(selected.sum())
        hits = int((selected & sensitive).sum())
        values.append((hits / n_selected, hits / n_sensitive, hits, n_selected))

    y = np.arange(len(values))
    offset = 0.16
    bar_h = 0.25
    precision = [v[0] for v in values]
    recall = [v[1] for v in values]
    ax.barh(y - offset, precision, height=bar_h, color=RED, label="Precision@100", zorder=2)
    ax.barh(y + offset, recall, height=bar_h, color=TEAL, label="Recall@100", zorder=2)
    labels = [
        "FragVC-P reversal\nTop 200", "Discordance ratio\nTop 200",
        "FragVC-P reversal\nAll 829", "scFOCAL discordance\nAll 829",
    ]
    ax.set_yticks(y, labels, fontsize=7.2)
    ax.set_xlim(0, 0.62)
    ax.set_xticks(np.arange(0, 0.7, 0.1), ["0", "10", "20", "30", "40", "50", "60"])
    ax.set_xlabel("Drug-level score (%)", labelpad=5)
    ax.invert_yaxis()
    clean_axes(ax)
    panel_title(ax, "Drug-level top-100 retrieval")
    for i, (p_value, r_value, hits, n_selected) in enumerate(values):
        ax.text(p_value + 0.009, i - offset, f"{100 * p_value:.1f}%  ({hits}/{n_selected})",
                va="center", fontsize=6.4, color=INK)
        ax.text(r_value + 0.009, i + offset, f"{100 * r_value:.1f}%  ({hits}/{n_sensitive})",
                va="center", fontsize=6.4, color=INK)
    ax.legend(frameon=False, fontsize=6.6, loc="upper right", bbox_to_anchor=(0.99, -0.20),
              ncol=2, borderaxespad=0, handlelength=1.5, columnspacing=1.2)


def ranking_bars(ax, matched, rank_column, title):
    """Plot the selected drug set in the visual language of the supplied reference."""
    grouped = matched.groupby("drug_name")
    summary = grouped.agg(
        rank=(rank_column, "min"),
        sensitive=("sensitive", "max"),
        response=("ln_ic50", lambda values: (-values).mean()),
        literature=("known_drug", lambda values: values.notna().any()),
    )
    response_pct = summary.response.rank(pct=True) * 100
    summary = summary.assign(response_pct=response_pct).sort_values("rank").head(16)
    y = np.arange(len(summary))
    colors = [RED if bool(v) else "#F5B9B2" for v in summary.sensitive]
    edges = [BLUE if bool(v) else "white" for v in summary.literature]
    ax.barh(y, summary.response_pct, color=colors, edgecolor=edges, linewidth=1.0, height=0.72)
    ax.set_yticks(y, summary.index, fontsize=7.5)
    ax.invert_yaxis()
    # Leave room for direct ``sensitive`` labels beyond the longest bars.
    ax.set_xlim(0, 120)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"])
    ax.set_xlabel("GDSC response percentile", labelpad=4)
    clean_axes(ax)
    panel_title(ax, title)


def ranking_comparison(axes, m1, m2):
    matched = pd.concat([m1, m2], ignore_index=True)
    ranking_bars(axes[0], matched, "rank_discordance", "scFOCAL discordance")
    ranking_bars(axes[1], matched, "rank_reversal", "FragVC-P reversal")
    axes[0].set_ylabel("Top-100 matched drugs", labelpad=5)
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="y", labelleft=True)
    axes[0].legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=RED, label="GDSC-sensitive"),
            plt.Rectangle((0, 0), 1, 1, color="#F5B9B2", label="Not sensitive"),
            plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=BLUE, label="Literature-associated"),
        ],
        frameon=False,
        fontsize=7.0,
        loc="lower right",
        bbox_to_anchor=(2.12, -0.25),
        ncol=3,
        handlelength=1.2,
        columnspacing=1.0,
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ln229-matched", required=True)
    parser.add_argument("--u251mg-matched", required=True)
    parser.add_argument("--output-a", required=True)
    parser.add_argument("--pdf-output-a")
    parser.add_argument("--output-b", required=True)
    parser.add_argument("--pdf-output-b")
    return parser.parse_args()


def main():
    args = parse_args()
    ln_matched = pd.read_csv(args.ln229_matched)
    u_matched = pd.read_csv(args.u251mg_matched)
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8.5, "axes.linewidth": 0.75,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
        "ytick.color": INK, "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    fig_a, ax_a = plt.subplots(figsize=(3.7, 3.8), dpi=300)
    metrics(ax_a, ln_matched, u_matched)
    fig_a.subplots_adjust(left=0.39, right=0.97, bottom=0.18, top=0.82)
    output_a = Path(args.output_a)
    output_a.parent.mkdir(parents=True, exist_ok=True)
    fig_a.savefig(output_a, dpi=300, bbox_inches="tight", pad_inches=0.06)
    if args.pdf_output_a:
        pdf_output_a = Path(args.pdf_output_a)
        pdf_output_a.parent.mkdir(parents=True, exist_ok=True)
        fig_a.savefig(pdf_output_a, bbox_inches="tight", pad_inches=0.06)

    fig_b, axes_b = plt.subplots(1, 2, figsize=(5.3, 5.0), dpi=300,
                                 gridspec_kw={"width_ratios": [1, 1]})
    ranking_comparison(axes_b, ln_matched, u_matched)
    fig_b.subplots_adjust(left=0.20, right=0.99, bottom=0.18, top=0.88, wspace=0.02)
    output_b = Path(args.output_b)
    output_b.parent.mkdir(parents=True, exist_ok=True)
    fig_b.savefig(output_b, dpi=300, bbox_inches="tight", pad_inches=0.06)
    if args.pdf_output_b:
        pdf_output_b = Path(args.pdf_output_b)
        pdf_output_b.parent.mkdir(parents=True, exist_ok=True)
        fig_b.savefig(pdf_output_b, bbox_inches="tight", pad_inches=0.06)


if __name__ == "__main__":
    main()
