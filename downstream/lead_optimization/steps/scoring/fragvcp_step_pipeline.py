"""Bridge FragVC-P predictions into the STEP1 -> STEP2 scoring flow."""
from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .disease_data import build_dzsig_for_disease
from .zrges_scorer import (
    aggregate_compound_scores,
    compute_or_load_background,
    compute_zrges_scores,
    objective_score_from_zrges,
)


PROJECT_ROOT = Path(__file__).resolve().parents[4]


@dataclass(frozen=True)
class Step1Outputs:
    bundle: Path


def project_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else PROJECT_ROOT / value


def safe_filename(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_")
    return cleaned or "run"


def _short_hash(parts: Sequence[object]) -> str:
    payload = "\n".join(str(part) for part in parts)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:10]


def _landmark_entrez_ids(landmark_csv: str | Path, expected_n: int) -> list[str]:
    landmark = pd.read_csv(project_path(landmark_csv))
    if "gene_id" not in landmark.columns:
        raise KeyError(f"landmark_geneinfo missing gene_id column: {landmark_csv}")
    entrez_ids = landmark["gene_id"].astype(str).tolist()
    if len(entrez_ids) != expected_n:
        raise ValueError(
            f"landmark_geneinfo has {len(entrez_ids)} rows, expected {expected_n}."
        )
    return entrez_ids


def _signature_id(smiles: str, cell_line: str, sig_idx: int) -> str:
    return f"{smiles}@@SIG@@{cell_line}@@sig{sig_idx}@@fragvcp"


def write_fragvcp_entrez_delta_input(
    inferencer,
    smiles_list: Sequence[str],
    cell_lines: Sequence[str],
    *,
    output_path: str | Path,
    landmark_csv: str | Path,
    batch_size: int = 32,
    num_workers: int = 0,
) -> tuple[Path, pd.DataFrame]:
    """Write FragVC-P 978-gene delta predictions as Entrez_ID x Signature_ID CSV."""
    smiles_values = [str(smiles) for smiles in smiles_list]
    if not smiles_values:
        raise ValueError("smiles_list is empty")

    usable_cells = [str(cell) for cell in cell_lines if str(cell) in inferencer.cell_baselines]
    if not usable_cells:
        raise ValueError(f"No requested cell lines have baselines: {list(cell_lines)[:6]}")

    entrez_ids = _landmark_entrez_ids(landmark_csv, inferencer.config.n_genes)
    columns: dict[str, np.ndarray] = {}
    sig_rows: list[dict[str, object]] = []

    sig_idx = 0
    for cell_line in usable_cells:
        delta = inferencer.predict_delta(
            smiles_values,
            cell_line,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        if delta.shape != (len(smiles_values), inferencer.config.n_genes):
            raise ValueError(
                f"predict_delta({cell_line!r}) returned {delta.shape}, "
                f"expected ({len(smiles_values)}, {inferencer.config.n_genes})."
            )
        for row_idx, smiles in enumerate(smiles_values):
            sig_idx += 1
            signature_id = _signature_id(smiles, cell_line, sig_idx)
            columns[signature_id] = delta[row_idx].astype(np.float32)
            sig_rows.append(
                {
                    "Signature_ID": signature_id,
                    "Compound_ID": smiles,
                    "SMILES": smiles,
                    "Cell_Line": cell_line,
                }
            )

    out = pd.DataFrame(columns, index=pd.Index(entrez_ids, name="Entrez_ID"))
    output_path = project_path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path)
    return output_path, pd.DataFrame(sig_rows)


def run_step1(
    *,
    run_id: str,
    input_files: Sequence[str | Path],
    out_dir: str | Path,
    ols_weight_file: str | Path,
    selected_gene_file: str | Path,
    top_k_ratio: float = 0.10,
    python_executable: str | Path = sys.executable,
) -> Step1Outputs:
    """Run STEP1 as a subprocess and return its output paths."""
    out_dir = project_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(python_executable),
        str(Path(__file__).with_name("step1.py")),
        "--run-id",
        str(run_id),
        "--input-files",
        *[str(project_path(path)) for path in input_files],
        "--ols-weight-file",
        str(project_path(ols_weight_file)),
        "--selected-gene-file",
        str(project_path(selected_gene_file)),
        "--out-dir",
        str(out_dir),
        "--top-k-ratio",
        str(top_k_ratio),
    ]
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)

    bundle_matches = sorted(out_dir.glob(f"L1000_{run_id}_OLS_Selected*_step1_bundle.pkl"))
    if not bundle_matches:
        raise FileNotFoundError(f"STEP1 bundle not found for run_id={run_id!r} in {out_dir}")
    return Step1Outputs(bundle=bundle_matches[-1])


def score_step1_outputs_for_disease(
    *,
    disease_name: str,
    step1_outputs: Step1Outputs,
    cfg: dict,
    dzsig_dir: str | Path | None = None,
    creeds_records=None,
    nci60_signatures=None,
) -> pd.DataFrame:
    """Compute STEP2-style disease scores from STEP1 matrix and signature map."""
    paths = cfg.get("paths", {})
    scoring = cfg.get("scoring", {})
    project_root = project_path(paths.get("project_root", "."))

    bundle = pd.read_pickle(step1_outputs.bundle)
    try:
        discrete_df = bundle["discrete_matrix"]
        signature_map = bundle["signature_map"]
    except KeyError as exc:
        raise KeyError(f"STEP1 bundle missing required key: {exc.args[0]}") from exc
    dzsig = build_dzsig_for_disease(
        disease_name,
        landmark_csv=project_path(paths.get("landmark_csv", project_root / "data" / "LINCS2020" / "landmark_geneinfo.csv")),
        source=cfg.get("disease_signature_source", "external"),
        creeds_records=creeds_records,
        nci60_signatures=nci60_signatures,
        dzsig_dir=project_path(dzsig_dir or paths.get("dzsig_dir", project_root / "data" / "dzsig")),
    )

    bg_cache_dir = project_path(paths.get("background_cache_dir", project_root / "fragvcp_screening" / "bg_cache"))
    bg_cache_dir.mkdir(parents=True, exist_ok=True)
    bg_df = compute_or_load_background(
        bg_cache_dir / f"BGRD__{safe_filename(disease_name)}.pkl",
        gene_pool=discrete_df.index.tolist(),
        dzsig=dzsig,
        n_permutations=int(scoring.get("n_permutations", 1500)),
        bin_step=int(scoring.get("bg_bin_step", 1)),
        n_processes=int(scoring.get("bg_n_processes", 4)),
        seed=int(scoring.get("bg_seed", 1)),
    )

    signature_scores = compute_zrges_scores(discrete_df, dzsig, bg_df)
    compound_scores = aggregate_compound_scores(signature_scores, signature_map)
    compound_scores["objective_score"] = objective_score_from_zrges(
        compound_scores["Z_RGES_median"].to_numpy()
    )
    compound_scores["disease_name"] = disease_name
    out = compound_scores.rename(
        columns={"Compound_ID": "smiles", "Z_RGES_median": "z_rges"}
    )
    return out[["smiles", "disease_name", "n_signatures", "z_rges", "objective_score"]].rename(
        columns={"n_signatures": "n_cells"}
    )


def score_smiles_with_step_pipeline(
    inferencer,
    smiles_list: Sequence[str],
    disease_name: str,
    cell_lines: Sequence[str],
    *,
    cfg: dict,
    dzsig_dir: str | Path | None = None,
    creeds_records=None,
    nci60_signatures=None,
    run_id_prefix: str = "fragvcp",
) -> pd.DataFrame:
    """Score SMILES for one disease through FragVC-P 978 Entrez delta -> STEP1 -> STEP2."""
    smiles_values = [str(smiles) for smiles in smiles_list]
    if not smiles_values:
        return pd.DataFrame(columns=["smiles", "disease_name", "n_cells", "z_rges", "objective_score"])

    paths = cfg.get("paths", {})
    scoring = cfg.get("scoring", {})
    run_id = safe_filename(
        f"{run_id_prefix}_{disease_name}_{_short_hash([*smiles_values, *cell_lines])}"
    )
    output_dir = project_path(paths.get("output_dir", "fragvcp_screening"))
    step_input_dir = project_path(paths.get("step_input_dir", output_dir / "step_inputs"))
    step1_out_dir = project_path(paths.get("step1_output_dir", paths.get("zscore_output_dir", "results/zscore/L1000_GPS_Input")))

    delta_path, _ = write_fragvcp_entrez_delta_input(
        inferencer,
        smiles_values,
        cell_lines,
        output_path=step_input_dir / f"{run_id}_978_entrez_delta.csv",
        landmark_csv=paths.get("landmark_csv", "data/LINCS2020/landmark_geneinfo.csv"),
        batch_size=int(scoring.get("batch_size", 32)),
        num_workers=int(scoring.get("num_workers", 0)),
    )
    step1_outputs = run_step1(
        run_id=run_id,
        input_files=[delta_path],
        out_dir=step1_out_dir,
        ols_weight_file=paths.get("ols_weight_file", "data/disease/Broad_OLS_WEIGHTS.csv"),
        selected_gene_file=paths.get("selected_gene_file", "data/disease/selected_genes.csv"),
        top_k_ratio=float(scoring.get("top_k_ratio", 0.10)),
    )
    return score_step1_outputs_for_disease(
        disease_name=disease_name,
        step1_outputs=step1_outputs,
        cfg=cfg,
        dzsig_dir=dzsig_dir,
        creeds_records=creeds_records,
        nci60_signatures=nci60_signatures,
    )
