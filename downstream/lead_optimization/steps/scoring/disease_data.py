"""Disease/cell-line metadata + DZSIG construction for Z-RGES."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd


def load_cell_disease_map(path: str | Path) -> dict[str, str]:
    with open(path, "r", encoding="utf-8") as handle:
        mapping = json.load(handle)
    return {str(cell): str(disease) for cell, disease in mapping.items()}


def cells_for_disease(cell_disease_map: dict[str, str], disease_name: str) -> list[str]:
    target = disease_name.strip().lower()
    return [cell for cell, disease in cell_disease_map.items() if disease.strip().lower() == target]


def list_diseases(cell_disease_map: dict[str, str]) -> list[str]:
    seen: list[str] = []
    for disease in cell_disease_map.values():
        if disease not in seen:
            seen.append(disease)
    return seen


def load_creeds_records(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_nci60_signatures(path: str | Path) -> dict[str, dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


# cell_disease_map disease names -> DZSIG__<TAG>.csv tags from data/dzsig/.
DEFAULT_DZSIG_TAG_MAP: dict[str, str] = {
    "colon cancer": "COLON",
    "lung cancer": "LUNG",
    "HCC": "HCC",
    "breast cancer": "BREAST",
    "prostate cancer": "PROSTATE",
    "ovarian cancer": "OVARIAN",
    "renal cancer": "KIDNEY",
    "melanoma": "MELANOMA",
    "cns cancer": "GBM",
    "leukemia": "AML",
}


def load_external_dzsig(
    disease_name: str,
    *,
    dzsig_dir: str | Path,
    tag_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    tag_map = {k.lower(): v for k, v in (tag_map or DEFAULT_DZSIG_TAG_MAP).items()}
    tag = tag_map.get(disease_name.strip().lower())
    if tag is None:
        raise ValueError(
            f"No DZSIG tag mapping for disease {disease_name!r}. "
            f"Configured: {sorted(tag_map)}"
        )
    csv_path = Path(dzsig_dir) / f"DZSIG__{tag}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"DZSIG file not found: {csv_path}")
    df = pd.read_csv(csv_path)
    cols = {c.lower(): c for c in df.columns}
    if "genesymbol" not in cols or "value" not in cols:
        raise ValueError(
            f"DZSIG file {csv_path} must have GeneSymbol and Value columns; got {list(df.columns)}"
        )
    df = df.rename(columns={cols["genesymbol"]: "GeneSymbol", cols["value"]: "Value"})
    df["GeneSymbol"] = df["GeneSymbol"].astype(str).str.upper()
    df = df.dropna(subset=["GeneSymbol", "Value"]).drop_duplicates(subset="GeneSymbol")
    df = df.sort_values("Value", ascending=False).reset_index(drop=True)
    return df.set_index("GeneSymbol")[["Value"]]


def _landmark_gene_symbols(landmark_csv: str | Path) -> list[str]:
    df = pd.read_csv(landmark_csv)
    return [str(s).upper() for s in df["gene_symbol"].tolist()]


def _creeds_signature_for_disease(records: list[dict], disease_name: str) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    query = disease_name.strip().lower()
    hit = next(
        (r for r in records if query in (r.get("disease_name") or r.get("name") or "").lower()),
        None,
    )
    if hit is None:
        raise ValueError(f"No CREEDS record found for disease: {disease_name!r}")

    def _normalize(entries: Iterable) -> list[tuple[str, float]]:
        out: list[tuple[str, float]] = []
        for entry in entries:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                out.append((str(entry[0]).upper(), float(entry[1])))
            elif isinstance(entry, str):
                out.append((entry.upper(), 0.0))
        return out

    return _normalize(hit.get("up_genes", [])), _normalize(hit.get("down_genes", []))


def _nci60_signature_for_disease(signatures: dict[str, dict], disease_name: str) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    query = disease_name.strip().lower()
    hit = next(
        (record for key, record in signatures.items() if key.strip().lower() == query),
        None,
    )
    if hit is None:
        raise ValueError(f"No NCI60 signature found for disease: {disease_name!r}")
    ups = [(str(g).upper(), 1.0) for g in hit.get("up_genes", [])]
    downs = [(str(g).upper(), -1.0) for g in hit.get("down_genes", [])]
    return ups, downs


def build_dzsig_for_disease(
    disease_name: str,
    *,
    landmark_csv: str | Path,
    source: str = "external",
    creeds_records: list[dict] | None = None,
    nci60_signatures: dict[str, dict] | None = None,
    dzsig_dir: str | Path | None = None,
    dzsig_tag_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Return DataFrame indexed by GeneSymbol with a 'Value' column.

    external: precomputed OCTAD/edgeR DZSIG csv (full transcriptome).
    creeds/nci60: filtered to L1000 landmark only.
    """
    if source == "external":
        if dzsig_dir is None:
            raise ValueError("dzsig_dir is required when source='external'")
        return load_external_dzsig(disease_name, dzsig_dir=dzsig_dir, tag_map=dzsig_tag_map)
    if source == "creeds":
        if creeds_records is None:
            raise ValueError("creeds_records is required when source='creeds'")
        ups, downs = _creeds_signature_for_disease(creeds_records, disease_name)
    elif source == "nci60":
        if nci60_signatures is None:
            raise ValueError("nci60_signatures is required when source='nci60'")
        ups, downs = _nci60_signature_for_disease(nci60_signatures, disease_name)
    else:
        raise ValueError(f"Unsupported disease signature source: {source!r}")

    landmark = set(_landmark_gene_symbols(landmark_csv))
    rows: dict[str, float] = {}
    for gene, weight in ups:
        if gene in landmark:
            rows[gene] = max(rows.get(gene, 0.0), abs(weight) or 1.0)
    for gene, weight in downs:
        if gene in landmark:
            value = -(abs(weight) or 1.0)
            existing = rows.get(gene)
            if existing is None or abs(value) > abs(existing):
                rows[gene] = value

    if not rows:
        raise ValueError(
            f"No landmark-overlapping genes for {disease_name!r} in source={source!r}"
        )

    df = pd.DataFrame({"GeneSymbol": list(rows.keys()), "Value": list(rows.values())})
    return df.sort_values("Value", ascending=False).reset_index(drop=True).set_index("GeneSymbol")
