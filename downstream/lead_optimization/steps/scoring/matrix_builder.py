"""Signature-level 1/-1/0 matrices from FragVC-P delta predictions."""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, Sequence

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from fragvc_p.inference import FragVCPInferencer


def _safe_token(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return token[:48] if token else "NA"


def discretize_top_bottom(values: np.ndarray, top_n: int = 100, bottom_n: int = 100) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    n = arr.shape[0]
    out = np.zeros(n, dtype=np.int8)
    if top_n > 0:
        out[np.argpartition(-arr, min(top_n, n - 1))[:top_n]] = 1
    if bottom_n > 0:
        out[np.argpartition(arr, min(bottom_n, n - 1))[:bottom_n]] = -1
    return out


def build_compound_matrix(
    inferencer: "FragVCPInferencer",
    smiles_list: Sequence[str],
    cell_lines: Sequence[str],
    *,
    top_n: int = 100,
    bottom_n: int = 100,
    batch_size: int = 32,
    num_workers: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """Run FragVC-P over (smiles x cells), preserve signatures, discretize.

    Returns (discrete_df, signature_map, smiles_to_cells). discrete_df is
    indexed by GeneSymbol with one column per (SMILES, cell line) signature,
    values in {-1, 0, +1}. signature_map links those signatures back to their
    compound and cell line for STEP2 compound-level aggregation.
    """
    if not smiles_list:
        raise ValueError("smiles_list is empty")
    if not cell_lines:
        raise ValueError("cell_lines is empty")

    usable_cells = [c for c in cell_lines if c in inferencer.cell_baselines]
    if not usable_cells:
        raise ValueError(
            f"None of the requested cell lines have an x1 baseline: {list(cell_lines)[:6]}..."
        )

    discrete_columns: dict[str, np.ndarray] = {}
    signature_rows: list[dict[str, object]] = []
    smiles_values = [str(smiles) for smiles in smiles_list]

    for cell_idx, cell_line in enumerate(usable_cells, start=1):
        delta = inferencer.predict_delta(
            smiles_list, cell_line, batch_size=batch_size, num_workers=num_workers,
        )
        if delta.shape != (len(smiles_values), inferencer.config.n_genes):
            raise ValueError(
                f"predict_delta({cell_line!r}) returned shape {delta.shape}, "
                f"expected ({len(smiles_values)}, {inferencer.config.n_genes})."
            )

        for cmpd_idx, smiles in enumerate(smiles_values, start=1):
            signature_id = (
                f"fragvcp__cmpd{cmpd_idx:06d}"
                f"__cell{cell_idx:04d}_{_safe_token(cell_line)}"
            )
            discrete_columns[signature_id] = discretize_top_bottom(
                delta[cmpd_idx - 1], top_n, bottom_n
            )
            signature_rows.append(
                {
                    "Signature_ID": signature_id,
                    "Compound_ID": smiles,
                    "Cell_Line": str(cell_line),
                    "SMILES": smiles,
                    "Compound_Index": cmpd_idx,
                    "Cell_Index": cell_idx,
                }
            )

    discrete_df = pd.DataFrame(
        discrete_columns,
        index=pd.Index(inferencer.landmark_gene_symbols, name="GeneSymbol"),
    ).astype(np.int8)
    signature_map = pd.DataFrame(signature_rows)
    smiles_to_cells = {smiles: list(usable_cells) for smiles in smiles_values}
    return discrete_df, signature_map, smiles_to_cells
