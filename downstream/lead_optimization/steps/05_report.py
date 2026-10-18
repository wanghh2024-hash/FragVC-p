"""Step 5: rank scored molecules and write a compact summary."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Scored CSV from step 4.")
    parser.add_argument("--ranked", required=True)
    parser.add_argument("--summary", required=True)
    args = parser.parse_args()

    scores = pd.read_csv(args.input)
    if "objective_score" not in scores.columns:
        raise KeyError("Scored CSV must contain 'objective_score'.")
    ranked = scores.sort_values("objective_score", ascending=False, ignore_index=True)
    ranked["rank_overall"] = range(1, len(ranked) + 1)
    ranked_path = Path(args.ranked)
    summary_path = Path(args.summary)
    ranked_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(ranked_path, index=False)
    pd.DataFrame(
        [{
            "n_scored": len(ranked),
            "best_objective_score": ranked["objective_score"].max() if len(ranked) else None,
            "best_z_rges": ranked["z_rges"].min() if len(ranked) and "z_rges" in ranked else None,
        }]
    ).to_csv(summary_path, index=False)
    print(f"ranked={len(ranked)} output={ranked_path.resolve()}")
    print(f"summary={summary_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
