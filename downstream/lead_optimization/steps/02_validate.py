"""Step 2: validate Direction 1 structures without an API or GPU."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from downstream.lead_optimization.src.validate import validate_csv


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--smiles-col", default="smiles")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    checked = validate_csv(args.input, args.output, smiles_col=args.smiles_col)
    n_valid = int(checked["structure_valid"].sum())
    print(f"validated={len(checked)} valid={n_valid} invalid={len(checked) - n_valid}")
    print(f"validation_table={Path(args.output).resolve()}")
    return 2 if args.strict and n_valid != len(checked) else 0


if __name__ == "__main__":
    raise SystemExit(main())
