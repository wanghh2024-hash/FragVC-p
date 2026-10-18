"""Reproduce the FragVC-P GDSC drug-response prediction (DRP) workflow.

The workflow is intentionally split into three resumable stages:

1. ``features`` builds cached KPGT representations for the GDSC drugs.
2. ``precompute`` runs the frozen FragVC-P backbone and caches pair features.
3. ``train`` fits and evaluates the response head under the published splits.

``all`` runs the three stages in order. Large inputs and generated outputs stay
outside the program files: place the companion data/checkpoint package at the
repository root as described in the root README.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DRP_ROOT = ROOT / "downstream" / "drp"
INPUT_DIR = DRP_ROOT / "inputs" / "gdsc_csg2a"
WORK_DIR = DRP_ROOT / "results"
DATA_DIR = ROOT / "data" / "LINCS2020"
CHECKPOINT = ROOT / "src" / "fragvc_p" / "weights" / "best_model.pt"
KPGT_CHECKPOINT = ROOT / "src" / "fragvc_p" / "kpgt_runtime" / "weights" / "base.pth"


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR,
                        help="processed GDSC input directory")
    parser.add_argument("--work-dir", type=Path, default=WORK_DIR,
                        help="ignored directory for DRP features and results")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR,
                        help="LINCS data directory from the companion package")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT,
                        help="formal FragVC-P checkpoint")
    parser.add_argument("--kpgt-checkpoint", type=Path, default=KPGT_CHECKPOINT,
                        help="KPGT base checkpoint")
    parser.add_argument("--device", default="cpu",
                        help="compute device (default: cpu; use cuda:0 when available)")


def _run(script: str, args: list[str]) -> None:
    command = [sys.executable, str(DRP_ROOT / "gdsc" / script), *args]
    subprocess.run(command, cwd=ROOT, check=True)


def _require(*paths: Path) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        joined = "\n  ".join(missing)
        raise SystemExit(
            "Missing required input. Download the companion data/checkpoint package "
            f"and place it at the documented paths:\n  {joined}"
        )


def _features(args: argparse.Namespace) -> None:
    out_dir = args.work_dir / "drug_features"
    _require(args.input_dir / "pairs.csv", args.data_dir / "KPGT_emb2304.pickle", args.kpgt_checkpoint)
    _run("build_drug_features.py", [
        "--pairs_csv", str(args.input_dir / "pairs.csv"),
        "--out_dir", str(out_dir),
        "--kpgt_checkpoint", str(args.kpgt_checkpoint),
        "--kpgt_repo", str(ROOT / "src" / "fragvc_p" / "kpgt_runtime"),
        "--lincs_emb_table", str(args.data_dir / "KPGT_emb2304.pickle"),
        "--device", args.device,
    ])


def _precompute(args: argparse.Namespace) -> None:
    out_dir = args.work_dir / "features"
    _require(
        args.input_dir / "pairs.csv",
        args.data_dir / "processed_data.h5",
        args.checkpoint,
        args.work_dir / "drug_features" / "kpgt_emb2304.pkl",
        args.work_dir / "drug_features" / "kpgt_nodes.pkl",
    )
    _run("precompute_features.py", [
        "--gdsc_dir", str(args.input_dir),
        "--drug_feat_dir", str(args.work_dir / "drug_features"),
        "--checkpoint", str(args.checkpoint),
        "--lincs_h5", str(args.data_dir / "processed_data.h5"),
        "--out_dir", str(out_dir),
        "--device", args.device,
    ])


def _train(args: argparse.Namespace) -> None:
    _require(args.work_dir / "features" / "pairs_index.csv")
    train_args = [
        "--feat_dir", str(args.work_dir / "features"),
        "--out_dir", str(args.work_dir / "train"),
        "--device", args.device,
    ]
    if args.schemes:
        train_args.extend(["--schemes", args.schemes])
    if args.folds:
        train_args.extend(["--folds", args.folds])
    _run("train_head.py", train_args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)

    for name, help_text in (
        ("features", "build cached KPGT representations for GDSC drugs"),
        ("precompute", "run the frozen FragVC-P backbone over GDSC pairs"),
        ("train", "train and evaluate the DRP response head"),
        ("all", "run features, precompute, and train in order"),
    ):
        command = sub.add_parser(name, help=help_text)
        _common(command)
        if name in {"train", "all"}:
            command.add_argument("--schemes", default="mixed,cell_blind,drug_blind,disjoint")
            command.add_argument("--folds", default="all", help="fold numbers, e.g. 0,1,2, or all")

    args = parser.parse_args()
    if args.stage == "features":
        _features(args)
    elif args.stage == "precompute":
        _precompute(args)
    elif args.stage == "train":
        _train(args)
    else:
        _features(args)
        _precompute(args)
        _train(args)


if __name__ == "__main__":
    main()
