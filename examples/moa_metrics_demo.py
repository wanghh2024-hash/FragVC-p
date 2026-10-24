"""Recompute the bundled MoA prediction metrics, using only files in this repository.

The repository ships the FragVC-P predicted and observed expression changes for the PLK
and HSP90 inhibitor sets under `vision/data/moa/predictions/fragvcp/`, together with the
summary written when they were produced (`vision/data/moa/fragvcp_full_metrics.json`).

This demo reads those predictions, recomputes the per-signature Pearson correlation with
`fragvc_p.metrics.pearson_per_sample`, and checks the result against the stored summary.
It needs no download, no GPU and no checkpoint, so it verifies that the installation and
the metric code work before anything larger is attempted.

What it is not: a benchmark result. The stored predictions cover two mode-of-action sets
in one export, and the fold and split composition recorded in the file is printed below so
that it is visible rather than implied. The evaluation settings of the paper are produced
by `src/fragvc_p/train.py`, see docs/REPRODUCE.md.

    python examples/moa_metrics_demo.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from fragvc_p.metrics import pearson_per_sample  # noqa: E402

MOA_SETS = (("plk", "PLK"), ("hsp90", "HSP90"))
TOLERANCE = 1e-6


def check_set(moa: str, key: str, moa_root: Path, reference: dict) -> bool:
    path = moa_root / "predictions" / "fragvcp" / f"{moa}_fragvcp.npz"
    if not path.is_file():
        raise SystemExit(f"missing bundled prediction file: {path}")

    data = np.load(path, allow_pickle=False)
    correlations = pearson_per_sample(data["delta_pred"], data["delta_true"])
    mean, median = float(correlations.mean()), float(np.median(correlations))

    expected = reference["rows"][key]
    deltas = (abs(mean - expected["mean_pcc"]), abs(median - expected["median_pcc"]))
    agrees = data["delta_pred"].shape[0] == expected["n_signatures"] and max(deltas) < TOLERANCE

    splits = ", ".join(sorted(set(data["split"].astype(str))))
    folds = ", ".join(str(value) for value in sorted(set(data["fold"].tolist())))
    print(f"{key} inhibitors")
    print(f"  signatures        {data['delta_pred'].shape[0]} x {data['delta_pred'].shape[1]} genes"
          f"   (summary records {expected['n_signatures']})")
    print(f"  split field       {splits}")
    print(f"  fold field        {folds}")
    print(f"  mean PCC          {mean:.6f}   stored {expected['mean_pcc']:.6f}   |diff| {deltas[0]:.2e}")
    print(f"  median PCC        {median:.6f}   stored {expected['median_pcc']:.6f}   |diff| {deltas[1]:.2e}")
    print(f"  agrees            {'yes' if agrees else 'NO'}")
    return agrees


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--moa_root", type=Path, default=ROOT / "vision" / "data" / "moa",
                        help="directory holding the bundled MoA predictions and summary")
    args = parser.parse_args()

    summary_path = args.moa_root / "fragvcp_full_metrics.json"
    if not summary_path.is_file():
        raise SystemExit(f"missing bundled summary: {summary_path}")
    reference = json.loads(summary_path.read_text())

    print(f"recomputing {reference['model']} metrics from {args.moa_root}\n")
    results = [check_set(moa, key, args.moa_root, reference) for moa, key in MOA_SETS]
    print()
    if all(results):
        print(f"all sets agree with the stored summary within {TOLERANCE:g}")
        return 0
    print("at least one set disagrees with the stored summary")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
