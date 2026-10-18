"""Load and query the filtered LINCS drug-profiles HDF5 file."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


@dataclass
class LincsProfiles:
    drug_ids: np.ndarray
    smiles: np.ndarray
    drug_moa: np.ndarray
    cluster_ids: np.ndarray
    cluster_moa: np.ndarray
    cell_ids: np.ndarray
    gene_ids: np.ndarray
    profiles: np.ndarray

    @classmethod
    def load(cls, path: str | Path) -> "LincsProfiles":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found")
        with h5py.File(path, "r") as f:
            return cls(
                drug_ids=_decode_bytes(f["drug_ids"][:]),
                smiles=_decode_bytes(f["smiles"][:]),
                drug_moa=_decode_bytes(f["drug_moa"][:]),
                cluster_ids=f["cluster_ids"][:].astype(np.int64),
                cluster_moa=_decode_bytes(f["cluster_moa"][:]),
                cell_ids=_decode_bytes(f["cell_ids"][:]),
                gene_ids=_decode_bytes(f["gene_ids"][:]),
                profiles=f["drug_profiles"][:].astype(np.float32),
            )

    def cluster_drug_indices(self, cluster_id: int) -> np.ndarray:
        return np.where(self.cluster_ids == cluster_id)[0]

    def cluster_top_genes(
        self,
        cluster_id: int,
        top_k: int = 5,
        cell_idx: int | None = None,
    ) -> list[tuple[str, float]]:
        """Return top-K most extreme genes for a cluster mean profile."""
        idx = self.cluster_drug_indices(cluster_id)
        if len(idx) == 0:
            return []
        sub = self.profiles[idx]
        if cell_idx is not None:
            mean_z = sub[:, cell_idx, :].mean(axis=0)
        else:
            mean_z = sub.mean(axis=(0, 1))
        order = np.argsort(-np.abs(mean_z))[:top_k]
        return [(str(self.gene_ids[i]), float(mean_z[i])) for i in order]

    def cluster_top_genes_specificity(
        self,
        cluster_id: int,
        top_k: int = 5,
        min_signal: float = 1.0,
    ) -> list[tuple[str, float]]:
        """One-vs-rest specificity: |mean z| inside cluster - |mean z| outside.

        Returns top-K genes ranked by specificity. Filters out genes whose
        in-cluster |mean z| is below ``min_signal`` to avoid picking genes that
        are 'specific' only because they are noise everywhere.
        """
        in_idx = self.cluster_drug_indices(cluster_id)
        if len(in_idx) == 0:
            return []

        all_idx = np.arange(len(self.drug_ids))
        out_idx = np.setdiff1d(all_idx, in_idx)

        in_profile = self.profiles[in_idx].mean(axis=(0, 1))
        if len(out_idx) == 0:
            out_profile = np.zeros_like(in_profile)
        else:
            out_profile = self.profiles[out_idx].mean(axis=(0, 1))

        in_abs = np.abs(in_profile)
        out_abs = np.abs(out_profile)
        spec = in_abs - out_abs

        mask = in_abs >= min_signal
        if not mask.any():
            return []
        spec_masked = np.where(mask, spec, -np.inf)

        order = np.argsort(-spec_masked)[:top_k]
        return [(str(self.gene_ids[i]), float(in_profile[i])) for i in order]

    def cluster_size(self, cluster_id: int) -> int:
        return int((self.cluster_ids == cluster_id).sum())

    def list_clusters_by_size(self, min_size: int = 3) -> list[tuple[int, str, int]]:
        """Return (cluster_id, cluster_moa_label, size), sorted by size desc."""
        unique = np.unique(self.cluster_ids)
        out = []
        for cid in unique:
            size = int((self.cluster_ids == cid).sum())
            if size < min_size:
                continue
            label = str(self.cluster_moa[int(cid)]) if int(cid) < len(self.cluster_moa) else f"cluster_{cid}"
            out.append((int(cid), label, size))
        out.sort(key=lambda x: -x[2])
        return out


def _decode_bytes(arr: np.ndarray) -> np.ndarray:
    if arr.dtype.kind in {"S", "O"}:
        return np.array(
            [
                x.decode("utf-8", errors="replace") if isinstance(x, (bytes, bytearray)) else str(x)
                for x in arr
            ]
        )
    return arr
