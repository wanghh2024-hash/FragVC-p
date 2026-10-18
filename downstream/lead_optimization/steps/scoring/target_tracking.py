"""SMILES canonicalization helpers for iterative candidate molecules."""

from __future__ import annotations

import pandas as pd
from rdkit import Chem


def _canonical_isomeric_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def annotate_target_hits(candidates: pd.DataFrame, smiles_col: str = "smiles") -> pd.DataFrame:
    """Canonicalize SMILES without adding target-hit annotations."""

    if smiles_col not in candidates.columns:
        raise KeyError(f"Missing required SMILES column: {smiles_col!r}")

    records = []
    for row in candidates.to_dict(orient="records"):
        original_smiles = row.get(smiles_col)
        canonical_smiles = _canonical_isomeric_smiles(str(original_smiles))
        tracked_smiles = canonical_smiles if canonical_smiles is not None else original_smiles
        row[smiles_col] = tracked_smiles
        records.append(row)

    return pd.DataFrame(records)
