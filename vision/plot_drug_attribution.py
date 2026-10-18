"""Publication figure: FragVC-P multi-granularity drug interpretability.

Panel a  Per-token cross-attention mass over the 4 fusion layers for the five
         drug-token granularities (global / fp / md / bond / fragment). Per-token
         (mass / number of real tokens) so the bond & fragment counts don't dominate;
         fragment usage rises into the deep layers -> the model uses every granularity.

Panel b  Per-drug masking attribution (reference triptych, fragment-level):
         left  = 2D structure, fragments coloured by importance (1 - PCC after zeroing
                 that fragment token); middle = fragment x cell-line consistency heatmap;
         right = bond-level token importances. Known-pharmacophore drugs are labelled.

Reads `vision/data/drug_attribution/` exports and writes
the final figure beside them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import image as mpimg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

ROOT = Path(__file__).resolve().parents[1]
EXPORT_DIR = ROOT / "vision" / "data" / "drug_attribution"

CATEGORY_LABELS = {"global": "global", "fp": "fingerprint", "md": "descriptor",
                   "bond": "bond", "fragment": "fragment"}
CATEGORY_COLORS = {"global": "#9AA0A6", "fp": "#7CB5EC", "md": "#8FCB7A",
                   "bond": "#B399CC", "fragment": "#E8743B"}

plt.rcParams.update({"font.family": "sans-serif", "font.size": 10,
                     "axes.linewidth": 0.9, "savefig.dpi": 300})


def despine(ax, keep=("left", "bottom")):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in keep)


def load_trimmed(path):
    """Crop the white border off a molecule PNG so it fills its axes."""
    img = mpimg.imread(str(path))
    arr = img[..., :3].astype(float)
    if arr.max() > 1.0:
        arr /= 255.0
    mask = arr.min(axis=2) < 0.96  # non-white pixels
    if not mask.any():
        return img
    ys, xs = np.where(mask)
    pad = 6
    y0, y1 = max(0, ys.min() - pad), min(img.shape[0] - 1, ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(img.shape[1] - 1, xs.max() + pad)
    return img[y0:y1 + 1, x0:x1 + 1]


def panel_letter(fig_or_ax, letter, x, y):
    fig_or_ax.text(x, y, letter, fontsize=16, fontweight="bold", va="top", ha="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export_dir", default=str(EXPORT_DIR))
    ap.add_argument("--out", default=str(EXPORT_DIR / "fig_drug_attribution.png"))
    args = ap.parse_args()
    edir = Path(args.export_dir)
    npz = np.load(edir / "drug_attribution.npz", allow_pickle=True)
    meta = json.load(open(edir / "drug_attribution.json"))
    categories = [str(c) for c in npz["categories"]]
    pertok = npz["pertok_mean"]          # [L, 5]
    n_layers = int(npz["n_layers"])
    drugs = meta["drugs"]
    n_drugs = len(drugs)

    fig = plt.figure(figsize=(11.2, 2.5 + 2.65 * n_drugs), constrained_layout=True)
    subfigs = fig.subfigures(2, 1, height_ratios=[2.4, 2.65 * n_drugs], hspace=0.02)

    # ----------------------- Panel a ----------------------- #
    axa = subfigs[0].subplots(1, 2, gridspec_kw={"width_ratios": [1.35, 0.78]})
    # left: grouped bars per layer
    x = np.arange(n_layers); w = 0.8 / 5
    for ci, cat in enumerate(categories):
        axa[0].bar(x + (ci - 2) * w, pertok[:, ci], width=w, color=CATEGORY_COLORS[cat],
                   edgecolor="white", linewidth=0.5, label=CATEGORY_LABELS[cat], zorder=3)
    axa[0].set_xticks(x); axa[0].set_xticklabels([f"L{i+1}" for i in range(n_layers)])
    axa[0].set_xlabel("Fusion layer"); axa[0].set_ylabel("Per-token attention\n(mass / real token)")
    axa[0].set_title("Per-token cross-attention by drug-token granularity", fontsize=11, pad=6)
    axa[0].grid(axis="y", color="#ececec", linewidth=0.7, zorder=0); axa[0].set_axisbelow(True)
    despine(axa[0])
    # right: per-granularity trend lines (emphasise deep-layer fragment rise)
    for cat in ["global", "fp", "md", "bond", "fragment"]:
        ci = categories.index(cat)
        axa[1].plot(x, pertok[:, ci], marker="o", ms=5, lw=1.8, color=CATEGORY_COLORS[cat],
                    label=CATEGORY_LABELS[cat])
    axa[1].set_xticks(x); axa[1].set_xticklabels([f"L{i+1}" for i in range(n_layers)])
    axa[1].set_xlabel("Fusion layer"); axa[1].set_ylabel("Per-token attention")
    axa[1].set_title("Fragment usage rises in deep layers", fontsize=11, pad=6)
    axa[1].grid(color="#ececec", linewidth=0.7); axa[1].set_axisbelow(True)
    despine(axa[1])
    # one shared legend, parked to the right of the (narrowed) trend panel — never over bars
    h, lab = axa[0].get_legend_handles_labels()
    axa[1].legend(h, lab, loc="center left", bbox_to_anchor=(1.04, 0.5), frameon=False,
                  fontsize=8.5, title="drug-token\ncategory", title_fontsize=8.5)
    panel_letter(subfigs[0], "a", 0.006, 0.99)

    # ----------------------- Panel b ----------------------- #
    panel_letter(subfigs[1], "b", 0.006, 0.995)
    # leading spacer column so the structures don't hug the left edge
    gs = subfigs[1].add_gridspec(n_drugs, 3, width_ratios=[0.26, 1.2, 1.45],
                                 hspace=0.12, wspace=0.28)
    for di, d in enumerate(drugs):
        imp_frag = npz[f"d{di}_imp_frag_mean"]
        imp_mat = npz[f"d{di}_imp_frag_mat"]          # [K, nf]
        imp_bond = npz[f"d{di}_imp_bond_mean"]
        cids = [str(c) for c in npz[f"d{di}_cids"]]
        nf = int(d["n_frag"])
        tag = d.get("display") or (d["name"] or "novel (cold-drug)")
        # interpretation of the most-important fragment
        if d.get("top_is_pharmacophore") and d.get("pharm_desc"):
            callout = f"top fragment = {d['pharm_desc']}"
        else:
            callout = "top fragment = boxed"

        # --- left: structure coloured by fragment importance (col 1; col 0 is a spacer) ---
        axm = subfigs[1].add_subplot(gs[di, 1]); axm.axis("off")
        mol_png = d.get("mol_png", "")
        local = edir / Path(mol_png).name if mol_png else None
        if local and local.exists():
            axm.imshow(load_trimmed(local))
        axm.set_title(f"{tag}\nmasked-fragment attribution · PCC {d['best_pcc']:.2f}",
                      fontsize=10.5, fontweight="bold")
        sm = ScalarMappable(norm=Normalize(float(imp_frag.min()), float(imp_frag.max())), cmap="viridis")
        cax = axm.inset_axes([0.22, -0.05, 0.56, 0.04])
        cb = subfigs[1].colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_label("fragment importance  (1 − PCC)", fontsize=7.5); cb.ax.tick_params(labelsize=6.5)

        # --- right: fragment x cell-line consistency heatmap (col 2) ---
        axh = subfigs[1].add_subplot(gs[di, 2])
        im = axh.imshow(imp_mat.T, aspect="auto", cmap="viridis", interpolation="nearest")
        frag_labels = [str(s) for s in npz[f"d{di}_frag_labels"]] if f"d{di}_frag_labels" in npz.files \
            else [f"F{i+1}" for i in range(nf)]
        axh.set_yticks(np.arange(nf))
        axh.set_yticklabels(frag_labels[:nf], fontsize=6.5, fontfamily="DejaVu Sans Mono")
        axh.set_xticks(np.arange(len(cids)))
        axh.set_xticklabels(cids, fontsize=6.5, rotation=45, ha="right")
        axh.set_xlabel("cell line", fontsize=8.5)
        axh.set_title(f"fragment × cell-line consistency\n{callout}", fontsize=9, pad=3)
        for s in axh.spines.values():
            s.set_visible(False)
        axh.tick_params(length=0)
        cb2 = subfigs[1].colorbar(im, ax=axh, fraction=0.045, pad=0.02)
        cb2.ax.tick_params(labelsize=6.5)
        # mark the most important fragment (orange box + orange bold label,
        # matching the brightest-coloured fragment on the structure)
        top = int(np.argmax(imp_frag))
        axh.add_patch(plt.Rectangle((-0.5, top - 0.5), len(cids), 1, fill=False,
                                    edgecolor="#E8743B", lw=1.8))
        for k, lab in enumerate(axh.get_yticklabels()):
            if k == top:
                lab.set_color("#E8743B"); lab.set_fontweight("bold")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {out}")
    print(f"Drugs: {[ (d['name'] or 'novel', d['drug_class'], round(d['best_pcc'],2)) for d in drugs ]}")


if __name__ == "__main__":
    main()
