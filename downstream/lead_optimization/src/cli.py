"""API-free validation and opt-in FragVC-P scoring commands."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from .validate import validate_csv


LEAD_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]


def repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict) or not isinstance(config.get("paths"), dict):
        raise ValueError("config must be a mapping with a 'paths' mapping")
    return config


def validation_output(input_path: Path, requested: str | Path | None) -> Path:
    if requested:
        return Path(requested)
    return input_path.with_name(f"{input_path.stem}_validation.csv")


def run_validate(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    output_path = validation_output(input_path, args.output)
    checked = validate_csv(input_path, output_path, smiles_col=args.smiles_col)
    n_valid = int(checked["structure_valid"].sum())
    print(f"validated={len(checked)} valid={n_valid} invalid={len(checked) - n_valid}")
    print(f"validation_table={output_path.resolve()}")
    return 2 if args.strict and n_valid != len(checked) else 0


def run_score(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    input_path = Path(args.input)
    validation_path = validation_output(input_path, args.validation_output)
    checked = validate_csv(input_path, validation_path, smiles_col=args.smiles_col)
    valid = checked.loc[checked["structure_valid"]].copy()
    if valid.empty:
        raise ValueError("No Direction 1-valid molecules remain after structure validation.")

    # Heavy model/GPU imports are deferred so `validate` stays CPU/API-free.
    from fragvc_p.inference import load_inferencer
    from ..steps.scoring.disease_data import cells_for_disease, load_cell_disease_map
    from ..steps.scoring.fragvcp_step_pipeline import score_smiles_with_step_pipeline

    paths = config["paths"]
    inferencer = load_inferencer(
        checkpoint_path=repo_path(paths["fragvcp_checkpoint"]),
        device=config.get("device", "cuda:0"),
        drug_feature_source=config.get("drug_feature_source", "table_then_kpgt"),
        kpgt_table_path=repo_path(paths["kpgt_table"]),
        kpgt_module=str(repo_path(paths["kpgt_module"])),
        kpgt_checkpoint_path=str(repo_path(paths["kpgt_checkpoint"])),
        kpgt_repo_path=str(repo_path(paths["kpgt_repo"])),
        kpgt_cache_path=repo_path(paths["kpgt_cache"]),
        kpgt_node_cache_path=repo_path(paths["kpgt_node_cache"]),
        modz_x1_path=repo_path(paths["modz_x1"]),
        landmark_csv=repo_path(paths["landmark_csv"]),
        processed_h5_path=repo_path(paths["processed_h5"]),
    )

    disease = args.disease or config.get("scoring", {}).get("target_disease", "HCC")
    mapping = load_cell_disease_map(repo_path(paths["cell_disease_map"]))
    cell_lines = cells_for_disease(mapping, disease)
    if not cell_lines:
        raise ValueError(f"No cell lines configured for disease {disease!r}.")

    smiles = valid["canonical_smiles"].drop_duplicates().tolist()
    scores = score_smiles_with_step_pipeline(
        inferencer,
        smiles,
        disease,
        cell_lines,
        cfg=config,
        dzsig_dir=repo_path(paths["dzsig_dir"]),
        run_id_prefix=args.run_id,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output_path, index=False)
    print(f"scored={len(scores)} disease={disease} cells={len(cell_lines)}")
    print(f"scores={output_path.resolve()}")
    print(f"validation_table={validation_path.resolve()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate", help="Validate a saved candidate CSV without an API or GPU.")
    validate.add_argument("--input", required=True, help="Candidate CSV.")
    validate.add_argument("--output", help="Derived validation CSV (default: beside input).")
    validate.add_argument("--smiles-col", default="smiles")
    validate.add_argument("--strict", action="store_true", help="Exit 2 if any row is invalid.")
    validate.set_defaults(func=run_validate)

    score = commands.add_parser("score", help="Validate, then run the migrated FragVC-P scoring pipeline.")
    score.add_argument("--input", required=True, help="Candidate CSV.")
    score.add_argument("--output", default=str(LEAD_ROOT / "result" / "scored.csv"))
    score.add_argument("--validation-output")
    score.add_argument("--smiles-col", default="smiles")
    score.add_argument("--config", default=str(LEAD_ROOT / "config.yaml"))
    score.add_argument("--disease", help="Override scoring.target_disease.")
    score.add_argument("--run-id", default="lead_opt")
    score.set_defaults(func=run_score)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))
