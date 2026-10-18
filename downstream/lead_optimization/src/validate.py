"""CPU-only structural validation for Direction 1 candidate molecules."""
from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold


RDLogger.DisableLog("rdApp.*")

BENZENE_SCAFFOLD = "c1ccccc1"
ALLOWED_DESIGN_TYPES = frozenset(
    {"substituted_benzene", "benzofused_heterocycle"}
)
METAL_ATOMIC_NUMBERS = frozenset(
    {3, 4, 11, 12, 13, 19, 20}
    | set(range(21, 33))
    | set(range(37, 52))
    | set(range(55, 85))
    | set(range(87, 117))
)
FIXED_SIDECHAIN = Chem.MolFromSmarts(
    "[c:1][C@H]([CH2][CH]([CH3])[CH3])[NH][C](=[O])"
    "[C@@H]([OH])[C@@H]([OH])[C@@H]([NH2])[CH2][CH]([CH3])[CH3]"
)


class ValidationResult(NamedTuple):
    is_valid: bool
    reason: str
    canonical_smiles: str | None
    valid_smiles: bool
    valid_sidechain: bool
    valid_scaffold: bool
    resolved_design_type: str | None


def _normalize_design_type(design_type: object) -> str | None:
    if design_type is None:
        return None
    if isinstance(design_type, float) and math.isnan(design_type):
        return None
    value = str(design_type).strip()
    return value or None


def _is_benzene_ring(mol: Chem.Mol, ring: tuple[int, ...]) -> bool:
    return len(ring) == 6 and all(
        mol.GetAtomWithIdx(index).GetAtomicNum() == 6
        and mol.GetAtomWithIdx(index).GetIsAromatic()
        for index in ring
    )


def _classify_scaffold(mol: Chem.Mol) -> str | None:
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    scaffold_smiles = Chem.MolToSmiles(
        scaffold, canonical=True, isomericSmiles=False
    )
    if scaffold_smiles == BENZENE_SCAFFOLD:
        return "substituted_benzene"

    rings = tuple(scaffold.GetRingInfo().AtomRings())
    if len(rings) != 2:
        return None
    benzene_rings = [ring for ring in rings if _is_benzene_ring(scaffold, ring)]
    if len(benzene_rings) != 1:
        return None
    benzene_ring = benzene_rings[0]
    heterocycle = rings[0] if rings[1] == benzene_ring else rings[1]
    if len(heterocycle) not in (5, 6):
        return None
    if not any(
        scaffold.GetAtomWithIdx(index).GetAtomicNum() in (7, 8, 16)
        for index in heterocycle
    ):
        return None

    shared_atoms = set(benzene_ring).intersection(heterocycle)
    if len(shared_atoms) != 2:
        return None
    first, second = tuple(shared_atoms)
    if scaffold.GetBondBetweenAtoms(first, second) is None:
        return None
    if set(range(scaffold.GetNumAtoms())) != set(benzene_ring).union(heterocycle):
        return None
    return "benzofused_heterocycle"


def validate_smiles(
    smiles: object, design_type: object = None
) -> ValidationResult:
    """Validate one molecule against the two Direction 1 design classes."""
    value = "" if smiles is None else str(smiles).strip()
    mol = Chem.MolFromSmiles(value)
    if mol is None:
        return ValidationResult(
            False, "invalid_smiles", None, False, False, False, None
        )

    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    if len(Chem.GetMolFrags(mol)) != 1:
        return ValidationResult(
            False,
            "disconnected_structure",
            canonical,
            True,
            False,
            False,
            None,
        )
    if any(
        atom.GetAtomicNum() in METAL_ATOMIC_NUMBERS for atom in mol.GetAtoms()
    ):
        return ValidationResult(
            False, "metal_present", canonical, True, False, False, None
        )

    sidechain_ok = bool(
        FIXED_SIDECHAIN
        and mol.HasSubstructMatch(FIXED_SIDECHAIN, useChirality=True)
    )
    resolved_design_type = _classify_scaffold(mol)
    scaffold_ok = resolved_design_type is not None
    requested_design_type = _normalize_design_type(design_type)

    if not sidechain_ok:
        reason = "sidechain_mismatch"
    elif not scaffold_ok:
        reason = "scaffold_not_allowed"
    elif (
        requested_design_type is not None
        and requested_design_type not in ALLOWED_DESIGN_TYPES
    ):
        reason = "invalid_design_type"
    elif (
        requested_design_type is not None
        and requested_design_type != resolved_design_type
    ):
        reason = "design_type_mismatch"
    else:
        reason = "ok"
    return ValidationResult(
        reason == "ok",
        reason,
        canonical,
        True,
        sidechain_ok,
        scaffold_ok,
        resolved_design_type,
    )


def validate_frame(frame: pd.DataFrame, smiles_col: str = "smiles") -> pd.DataFrame:
    """Return the input rows plus explicit Direction 1 validation columns."""
    if smiles_col not in frame.columns:
        raise KeyError(f"Missing required SMILES column: {smiles_col!r}")
    output = frame.copy()
    if "design_type" in output.columns:
        design_types = output["design_type"]
    else:
        design_types = [None] * len(output)
    checks = [
        validate_smiles(value, design_type=design_type)
        for value, design_type in zip(output[smiles_col], design_types)
    ]
    output["canonical_smiles"] = [check.canonical_smiles for check in checks]
    output["valid_smiles"] = [check.valid_smiles for check in checks]
    output["valid_sidechain"] = [check.valid_sidechain for check in checks]
    output["valid_scaffold"] = [check.valid_scaffold for check in checks]
    output["resolved_design_type"] = [
        check.resolved_design_type for check in checks
    ]
    output["structure_valid"] = [check.is_valid for check in checks]
    output["validation_reason"] = [check.reason for check in checks]
    return output


def validate_csv(
    input_path: str | Path,
    output_path: str | Path,
    smiles_col: str = "smiles",
) -> pd.DataFrame:
    """Validate a saved candidate CSV and write the derived review table."""
    output = validate_frame(pd.read_csv(input_path), smiles_col=smiles_col)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False)
    return output
