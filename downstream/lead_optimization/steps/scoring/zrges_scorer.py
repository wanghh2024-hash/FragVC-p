"""Z-RGES scoring API backed by the new STEP2 implementation."""
from __future__ import annotations

from multiprocessing import Pool
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .step2 import calculate_gene_contributions, profile_score, score_norm_rges, single_run


def _rank_dzsig(dzsig: pd.DataFrame) -> pd.DataFrame:
    if "Value" not in dzsig.columns:
        raise ValueError("dzsig must have a 'Value' column for ranking.")
    dz_de = dzsig.copy()
    dz_de.index = dz_de.index.astype(str)
    dz_de = dz_de[~dz_de.index.duplicated(keep="first")]
    dz_de["RANK"] = dz_de["Value"].rank(ascending=False)
    return dz_de


def _background_params(
    bin_sizes: Iterable[int],
    dz_de: pd.DataFrame,
    n_permutations: int,
    gene_pool: list[str],
) -> Iterable[tuple[int, pd.DataFrame, int, list[str]]]:
    for size in bin_sizes:
        yield size, dz_de, n_permutations, gene_pool


def compute_or_load_background(
    cache_path: str | Path,
    *,
    gene_pool: Iterable[str],
    dzsig: pd.DataFrame,
    n_permutations: int = 1500,
    bin_step: int = 1,
    n_processes: int = 4,
    seed: int = 1,
) -> pd.DataFrame:
    """Build or load STEP2-style Z-RGES background buckets.

    The returned DataFrame is indexed by ``Up_<size>`` and ``Down_<size>`` and
    can be passed directly to ``compute_zrges_scores``.
    """
    cache_path = Path(cache_path)
    if cache_path.exists():
        return pd.read_pickle(cache_path)

    np.random.seed(seed)
    dz_de = _rank_dzsig(dzsig)
    pool = [str(g) for g in gene_pool if str(g) in dz_de.index]
    if len(pool) < 100:
        raise ValueError(
            f"compound genes and disease genes overlap too little: {len(pool)}"
        )

    step = max(1, int(bin_step))
    bin_sizes = range(2, len(pool), step)
    rows: list[list[float]] = []
    titles: list[str] = []

    params = _background_params(bin_sizes, dz_de, n_permutations, pool)
    if n_processes <= 1:
        iterator = map(single_run, params)
    else:
        worker_pool = Pool(n_processes)
        iterator = worker_pool.imap(single_run, params)

    try:
        for tmp_up, tmp_down, size in iterator:
            rows.append(tmp_up)
            rows.append(tmp_down)
            titles.extend([f"Up_{size}", f"Down_{size}"])
    finally:
        if n_processes > 1:
            worker_pool.close()
            worker_pool.join()

    bg = pd.DataFrame(
        data=rows,
        index=titles,
        columns=[f"RGES_Rnd{i}" for i in range(n_permutations)],
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    bg.to_pickle(cache_path)
    return bg


def compute_zrges_scores(
    cmpd_matrix: pd.DataFrame,
    dzsig: pd.DataFrame,
    bg_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute signature-level Z-RGES for a GeneSymbol x signature matrix.

    This preserves the old notebook-facing API while using the new STEP2
    signature scoring routine.
    """
    dz_de = _rank_dzsig(dzsig)
    library = cmpd_matrix.copy()
    library.index = library.index.astype(str)
    library = library[~library.index.duplicated(keep="first")]
    library = library.loc[library.index.intersection(dz_de.index)]
    if library.empty:
        raise ValueError("Compound library and disease signature have no gene overlap.")

    rows: list[tuple[str, float]] = []
    for signature_id, profile in library.T.iterrows():
        _, z_rges, _ = profile_score(
            (str(signature_id), profile, dz_de, bg_df, score_norm_rges)
        )
        rows.append((str(signature_id), float(z_rges)))

    scores = pd.DataFrame(rows, columns=["ID", "Z_RGES"])
    scores["Signature_ID"] = scores["ID"]
    scores["objective_score"] = objective_score_from_zrges(scores["Z_RGES"].to_numpy())
    return scores.sort_values(
        ["objective_score", "Z_RGES"],
        ascending=[False, True],
        ignore_index=True,
    )


def compute_signature_gene_contributions(
    cmpd_matrix: pd.DataFrame,
    dzsig: pd.DataFrame,
) -> pd.DataFrame:
    """Return STEP2-style signature-level gene contribution rows."""
    dz_de = _rank_dzsig(dzsig)
    library = cmpd_matrix.copy()
    library.index = library.index.astype(str)
    library = library[~library.index.duplicated(keep="first")]
    library = library.loc[library.index.intersection(dz_de.index)]
    rows: list[tuple[str, str, float]] = []
    for signature_id, profile in library.T.iterrows():
        up_genes = set(profile.loc[profile == 1].index)
        down_genes = set(profile.loc[profile == -1].index)
        for gene, contribution in calculate_gene_contributions(up_genes, down_genes, dz_de).items():
            rows.append((str(signature_id), str(gene), float(contribution)))
    return pd.DataFrame(rows, columns=["Signature_ID", "GeneSymbol", "Contribution_sg"])


def aggregate_compound_scores(
    signature_scores: pd.DataFrame,
    signature_map: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate STEP2 signature-level Z-RGES rows to compound-level rows."""
    sigmap = signature_map.copy()
    sigmap["Signature_ID"] = sigmap["Signature_ID"].astype(str)
    sigmap["Compound_ID"] = sigmap["Compound_ID"].astype(str)

    scores = signature_scores.copy()
    if "Signature_ID" not in scores.columns:
        if "ID" not in scores.columns:
            raise KeyError("signature_scores must contain Signature_ID or ID")
        scores["Signature_ID"] = scores["ID"].astype(str)
    scores["Signature_ID"] = scores["Signature_ID"].astype(str)

    merged = scores.merge(sigmap, on="Signature_ID", how="left")
    if merged["Compound_ID"].isna().any():
        missing = merged.loc[merged["Compound_ID"].isna(), "Signature_ID"].head(10).tolist()
        raise ValueError(f"Signature_ID values missing from signature_map: {missing}")

    out = (
        merged.groupby("Compound_ID")
        .agg(
            Z_RGES_median=("Z_RGES", "median"),
            Z_RGES_mean=("Z_RGES", "mean"),
            Z_RGES_min=("Z_RGES", "min"),
            Z_RGES_max=("Z_RGES", "max"),
            n_signatures=("Z_RGES", "size"),
            negative_fraction=("Z_RGES", lambda values: float((values < 0).mean())),
        )
        .reset_index()
        .sort_values("Z_RGES_median", ignore_index=True)
    )
    out["objective_score"] = objective_score_from_zrges(out["Z_RGES_median"].to_numpy())
    return out


def therapeutic_score_from_zrges(
    z_rges: float | np.ndarray,
    *,
    scale: float = 1.5,
) -> float | np.ndarray:
    """Map Z-RGES to a bounded therapeutic score; lower Z-RGES is better."""
    z = np.asarray(z_rges, dtype=np.float64)
    safe_scale = max(float(scale), np.finfo(np.float64).eps)
    score = 1.0 / (1.0 + np.exp(z / safe_scale))
    if np.isscalar(z_rges):
        return float(score)
    return score


def objective_score_from_zrges(z_rges: float | np.ndarray) -> float | np.ndarray:
    """Optimization score for FragVC iteration: larger is better."""
    z = np.asarray(z_rges, dtype=np.float64)
    score = -z
    if np.isscalar(z_rges):
        return float(score)
    return score
