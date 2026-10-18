"""Step 3: generate FragVC-P delta profiles with the root fragvc_p package."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fragvc_p.inference import load_inferencer
from downstream.lead_optimization.src.cli import load_config, repo_path
from downstream.lead_optimization.steps.scoring.disease_data import (
    cells_for_disease,
    load_cell_disease_map,
)
from downstream.lead_optimization.steps.scoring.fragvcp_step_pipeline import (
    write_fragvcp_entrez_delta_input,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Validated CSV from step 2.")
    parser.add_argument("--output", required=True, help="978-gene delta CSV.")
    parser.add_argument("--signature-map", required=True)
    parser.add_argument("--config", default="downstream/lead_optimization/config.yaml")
    parser.add_argument("--disease")
    args = parser.parse_args()

    config = load_config(args.config)
    paths = config["paths"]
    candidates = pd.read_csv(args.input)
    if "structure_valid" in candidates.columns:
        candidates = candidates.loc[candidates["structure_valid"]]
    smiles_col = "canonical_smiles" if "canonical_smiles" in candidates.columns else "smiles"
    smiles = candidates[smiles_col].dropna().astype(str).drop_duplicates().tolist()
    if not smiles:
        raise ValueError("No valid candidate SMILES were found.")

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
    cells = cells_for_disease(mapping, disease)
    if not cells:
        raise ValueError(f"No cell lines configured for disease {disease!r}.")

    output, signature_map = write_fragvcp_entrez_delta_input(
        inferencer,
        smiles,
        cells,
        output_path=args.output,
        landmark_csv=repo_path(paths["landmark_csv"]),
        batch_size=int(config.get("scoring", {}).get("batch_size", 32)),
        num_workers=int(config.get("scoring", {}).get("num_workers", 0)),
    )
    signature_path = Path(args.signature_map)
    signature_path.parent.mkdir(parents=True, exist_ok=True)
    signature_map.to_csv(signature_path, index=False)
    print(f"molecules={len(smiles)} cells={len(cells)} delta={output.resolve()}")
    print(f"signature_map={signature_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
