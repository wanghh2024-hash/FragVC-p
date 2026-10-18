"""Step 1: optionally generate candidates with the migrated LLM helper."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from downstream.lead_optimization.src.cli import load_config, repo_path
from downstream.lead_optimization.src.llm import LLMClient, llm_generate_screening_records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parents", required=True, help="Parent CSV with a smiles column.")
    parser.add_argument("--output", required=True, help="Candidate CSV to write.")
    parser.add_argument("--config", default="downstream/lead_optimization/config.yaml")
    parser.add_argument("--n-candidates", type=int, default=20)
    args = parser.parse_args()

    config = load_config(args.config)
    llm = config["llm"]
    parents = pd.read_csv(args.parents)
    if "smiles" not in parents.columns:
        raise KeyError("Parent CSV must contain a 'smiles' column.")
    rows = parents.to_dict(orient="records")
    for index, row in enumerate(rows):
        row.setdefault("sample_idx", index)
        row.setdefault("score_mean", row.get("best_objective_score", 0.0))

    client = LLMClient(llm["api_key"], llm["base_url"], llm["model"])
    records = llm_generate_screening_records(
        client,
        prompt_path=repo_path(llm["prompt"]),
        parent_molecules=rows,
        disease_name=config.get("scoring", {}).get("target_disease", "HCC"),
        scaffold=llm["scaffold"],
        n_candidates=args.n_candidates,
        retry=int(config.get("screening", {}).get("retry", 6)),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(output, index=False)
    print(f"candidates={len(records)} output={output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
