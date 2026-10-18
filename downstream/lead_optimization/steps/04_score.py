"""Step 4: run the migrated STEP1/STEP2 Z-RGES scoring modules."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from downstream.lead_optimization.src.cli import load_config, repo_path
from downstream.lead_optimization.steps.scoring.fragvcp_step_pipeline import (
    run_step1,
    score_step1_outputs_for_disease,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delta", required=True, help="Delta CSV from step 3.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--run-id", default="lead_opt")
    parser.add_argument("--config", default="downstream/lead_optimization/config.yaml")
    parser.add_argument("--disease")
    args = parser.parse_args()

    config = load_config(args.config)
    paths = config["paths"]
    disease = args.disease or config.get("scoring", {}).get("target_disease", "HCC")
    outputs = run_step1(
        run_id=args.run_id,
        input_files=[args.delta],
        out_dir=paths["step1_output_dir"],
        ols_weight_file=paths["ols_weight_file"],
        selected_gene_file=paths["selected_gene_file"],
        top_k_ratio=float(config.get("scoring", {}).get("top_k_ratio", 0.1)),
    )
    scores = score_step1_outputs_for_disease(
        disease_name=disease,
        step1_outputs=outputs,
        cfg=config,
        dzsig_dir=repo_path(paths["dzsig_dir"]),
    )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(destination, index=False)
    print(f"scored={len(scores)} output={destination.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
