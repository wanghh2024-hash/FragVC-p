from __future__ import annotations

import json
import math
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .drug_tokens import build_fragment_ecfp_cache, smiles_to_fragment_ecfp_features
from .kpgt import DEFAULT_KPGT_CHECKPOINT_PATH, DEFAULT_KPGT_MODULE, DEFAULT_KPGT_REPO_PATH, KPGTFeatureProvider
from .utils import (
    load_from_hdf,
    save_to_hdf,
    seed_worker,
    setup_seed,
    split_data,
    split_data_cells_cv,
    split_data_cells_cv_grouped,
    split_data_group_cv_grouped,
)


def digitize_expression(values: np.ndarray, bin_edges: np.ndarray) -> np.ndarray:
    return np.digitize(values, bin_edges, right=False).astype(np.int64)


def compute_gene_bin_edges(x1: np.ndarray, x2: np.ndarray, num_bins: int) -> np.ndarray:
    """Equal-frequency bin edges over the pooled x1/x2 distribution (num_bins-1 edges)."""
    if num_bins < 2:
        raise ValueError("gene_num_bins must be at least 2")
    pooled = np.concatenate(
        [
            np.asarray(x1, dtype=np.float32).reshape(-1),
            np.asarray(x2, dtype=np.float32).reshape(-1),
        ]
    )
    quantile_points = np.linspace(0.0, 1.0, num_bins + 1)[1:-1]
    return np.quantile(pooled, quantile_points).astype(np.float32)


@dataclass
class LincsSplitBundle:
    train_loader: DataLoader
    valid_loader: DataLoader
    test_loader: DataLoader
    split_stats: dict
    train_data: dict
    valid_data: dict
    test_data: dict


class LincsPerturbationDataset(Dataset):
    def __init__(
        self,
        lincs_data: dict,
        split_data_dict: dict,
        idx2smi: dict,
        drug_feature_provider: KPGTFeatureProvider,
        fragment_feature_cache: dict[str, np.ndarray] | None = None,
        max_fragment_tokens: int = 24,
        fragment_fp_bits: int = 1024,
        fragment_fp_radius: int = 2,
        gene_bin_edges: np.ndarray | None = None,
        node_feat_cache: dict[str, np.ndarray] | None = None,
        max_kpgt_nodes: int = 64,
        kpgt_node_dim: int = 768,
        subset_size: int | None = None,
        drug_target_map: dict[str, list[int] | dict[str, float]] | None = None,
        cell_label_map: dict[str, int] | None = None,
    ) -> None:
        self.lincs_data = lincs_data
        self.split_data = split_data_dict
        self.idx2smi = idx2smi
        self.drug_feature_provider = drug_feature_provider
        self.fragment_feature_cache = fragment_feature_cache or {}
        self.max_fragment_tokens = max_fragment_tokens
        self.fragment_fp_bits = fragment_fp_bits
        self.fragment_fp_radius = fragment_fp_radius
        self.gene_bin_edges = gene_bin_edges
        self.node_feat_cache = node_feat_cache
        self.max_kpgt_nodes = int(max_kpgt_nodes)
        self.kpgt_node_dim = int(kpgt_node_dim)
        self.n_genes = int(lincs_data["x1"].shape[1])
        self.drug_target_map = self._validate_drug_target_map(drug_target_map or {})
        self.cell_label_map = cell_label_map or {}
        self.indices = np.asarray(split_data_dict["LINCS_index"])
        if subset_size is not None and subset_size > 0:
            self.indices = self.indices[:subset_size]
            self.mol_ids = np.asarray(split_data_dict["canonical_smiles"])[:subset_size]
            self.cids = np.asarray(split_data_dict["cid"])[:subset_size]
            self.sigs = np.asarray(split_data_dict["sig"])[:subset_size]
        else:
            self.mol_ids = np.asarray(split_data_dict["canonical_smiles"])
            self.cids = np.asarray(split_data_dict["cid"])
            self.sigs = np.asarray(split_data_dict["sig"])

    def _validate_drug_target_map(
        self, drug_target_map: dict[str, list[int] | dict[str, float]]
    ) -> dict[str, np.ndarray]:
        validated: dict[str, np.ndarray] = {}
        for smiles, indices in drug_target_map.items():
            target_weights = np.zeros(self.n_genes, dtype=np.float32)
            if isinstance(indices, dict):
                entries = ((int(index), float(weight)) for index, weight in indices.items())
            else:
                entries = ((int(index), 1.0) for index in indices)
            for index, weight in entries:
                if index < 0 or index >= self.n_genes:
                    raise ValueError(f"Target index for {smiles!r} must be in [0, {self.n_genes - 1}]")
                if weight < 0:
                    raise ValueError(f"Target weight for {smiles!r} must be non-negative")
                target_weights[index] = max(target_weights[index], weight)
            if not np.any(target_weights > 0):
                continue
            validated[str(smiles)] = target_weights
        return validated

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def _resolve_smiles(self, mol_value) -> tuple[str, str]:
        if isinstance(mol_value, (np.integer, int)):
            key = int(mol_value)
            return str(key), str(self.idx2smi[key])
        if isinstance(mol_value, (bytes, bytearray, np.bytes_)):
            mol_value = mol_value.decode("utf-8")
        mol_str = str(mol_value)
        if mol_str.isdigit():
            key = int(mol_str)
            if key in self.idx2smi:
                return mol_str, str(self.idx2smi[key])
        return mol_str, mol_str

    def __getitem__(self, index: int) -> dict:
        row_index = int(self.indices[index])
        mol_id, smiles = self._resolve_smiles(self.mol_ids[index])
        drug_feature = self.drug_feature_provider.get(smiles)

        # Fragment tokens: each BRICS fragment's ECFP fingerprint (precomputed cache).
        fragment_features = self.fragment_feature_cache.get(smiles)
        if fragment_features is None:
            fragment_features = smiles_to_fragment_ecfp_features(
                smiles,
                max_tokens=self.max_fragment_tokens,
                fp_bits=self.fragment_fp_bits,
                fp_radius=self.fragment_fp_radius,
            )

        # KPGT per-node (bond/triplet) features, padded to max_kpgt_nodes with a mask.
        node_feats = np.zeros((self.max_kpgt_nodes, self.kpgt_node_dim), dtype=np.float32)
        node_mask = np.zeros((self.max_kpgt_nodes,), dtype=bool)
        nd = self.node_feat_cache.get(smiles) if self.node_feat_cache is not None else None
        if nd is not None and len(nd) > 0:
            nd = np.asarray(nd, dtype=np.float32)[: self.max_kpgt_nodes]
            node_feats[: nd.shape[0]] = nd
            node_mask[: nd.shape[0]] = True

        x1 = np.asarray(self.lincs_data["x1"][row_index], dtype=np.float32)
        x2 = np.asarray(self.lincs_data["x2"][row_index], dtype=np.float32)

        x1_binned = digitize_expression(x1, self.gene_bin_edges)
        drug_target_mask = np.zeros(self.n_genes, dtype=np.float32)
        target_weights = self.drug_target_map.get(smiles)
        if target_weights is not None:
            drug_target_mask[:] = target_weights

        return {
            "x1": torch.from_numpy(x1),
            "x2": torch.from_numpy(x2),
            "x1_binned": torch.from_numpy(x1_binned),
            "drug_feature": torch.from_numpy(drug_feature),
            "drug_fragment_features": torch.tensor(np.asarray(fragment_features), dtype=torch.float32),
            "drug_node_feats": torch.from_numpy(node_feats),
            "drug_node_mask": torch.from_numpy(node_mask),
            "drug_target_mask": torch.from_numpy(drug_target_mask),
            "cell_label": torch.tensor(self.cell_label_map.get(str(self.cids[index]), -1), dtype=torch.long),
            "mol_id": mol_id,
            "cid": str(self.cids[index]),
            "sig": str(self.sigs[index]),
            "smiles": str(smiles),
        }


def _resolve_default_paths(
    data_path: str | None,
    molecule_path: str | None,
    molecule_feature_path: str | None,
) -> tuple[Path, Path, Path]:
    project_root = Path(__file__).resolve().parents[2]
    data_dir = project_root / "data" / "LINCS2020"
    return (
        Path(data_path) if data_path else data_dir / "processed_data.h5",
        Path(molecule_path) if molecule_path else data_dir / "idx2smi.pickle",
        Path(molecule_feature_path) if molecule_feature_path else data_dir / "KPGT_emb2304.pickle",
    )


def _load_split(
    data: dict,
    split_type: str,
    seed: int,
    train_cell_count: str,
    train_h5: str | None = None,
    valid_h5: str | None = None,
    test_h5: str | None = None,
    fold_id: int | None = None,
) -> tuple[dict, dict, dict]:
    if split_type == "pre_split":
        if not train_h5 or not valid_h5 or not test_h5:
            raise ValueError("pre_split requires --train_h5/--valid_h5/--test_h5")
        return load_from_hdf(train_h5), load_from_hdf(valid_h5), load_from_hdf(test_h5)
    if split_type in {"random_split", "smiles_split"}:
        return split_data(data, n_folds=5, split_type=split_type, rnds=seed)
    if split_type in {"random_split_x41", "smiles_split_x41"}:
        # reference grouped warm-start / cold-drug: 4:1 train:test, no validation set.
        if fold_id is None:
            raise ValueError(f"{split_type} requires --fold_id in [0,4]")
        key = "sig" if split_type == "random_split_x41" else "canonical_smiles"
        return split_data_group_cv_grouped(data, fold_id=fold_id, group_key=key, n_folds=5)
    if split_type == "cells_split_x41":
        # reference grouped cold-cell: 4:1 train:test over cell lines, no validation set.
        if fold_id is None:
            raise ValueError("cells_split_x41 requires --fold_id in [0,4]")
        return split_data_cells_cv_grouped(data, fold_id=fold_id, n_folds=5)
    if split_type == "cells_split":
        # reference grouped cold-cell: proper fivefold CV grouped by cell line.
        # Each --fold_id (0..4) holds out a distinct 1/5 of cell lines as test
        # (next fold = valid), so every cell line is tested exactly once.
        if fold_id is None:
            raise ValueError("cells_split requires --fold_id in [0,4] (proper 5-fold CV over cell lines)")
        return split_data_cells_cv(data, fold_id=fold_id, n_folds=5)
    if split_type == "smiles_split_final":
        # Final/deployment model: 90% train, 10% valid (no test), grouped by SMILES.
        return split_data(data, n_folds=10, split_type="smiles_split", rnds=seed, final=True)
    raise ValueError(f"Unsupported split_type: {split_type}")


def _split_stats(pair: dict) -> dict:
    return {
        "rows": int(len(pair["LINCS_index"])),
        "unique_cells": int(len(set(pair["cid"]))),
        "unique_smiles": int(len(set(pair["canonical_smiles"]))),
    }


def load_drug_target_map(path: str | Path) -> dict[str, list[int] | dict[str, float]]:
    """Load a SMILES-to-gene-index/weight map from JSON or pickle."""
    target_path = Path(path)
    if not target_path.is_file():
        raise FileNotFoundError(f"Drug-target map not found: {target_path}")
    if target_path.suffix.lower() in {".pickle", ".pkl"}:
        with open(target_path, "rb") as handle:
            mapping = pickle.load(handle)
    elif target_path.suffix.lower() == ".json":
        with open(target_path) as handle:
            mapping = json.load(handle)
    else:
        raise ValueError("Drug-target map must be a .json, .pickle, or .pkl file")
    if not isinstance(mapping, dict):
        raise TypeError("Drug-target map must contain a dictionary")
    normalized = {}
    for smiles, indices in mapping.items():
        if isinstance(indices, dict):
            normalized[str(smiles)] = {str(index): float(weight) for index, weight in indices.items()}
        else:
            normalized[str(smiles)] = list(indices)
    return normalized


def _target_coverage_stats(
    pair: dict, drug_target_map: dict[str, list[int] | dict[str, float]]
) -> dict:
    smiles_values = []
    for value in pair["canonical_smiles"]:
        if isinstance(value, (bytes, bytearray, np.bytes_)):
            value = value.decode("utf-8")
        smiles_values.append(str(value))
    annotated_rows = [smiles for smiles in smiles_values if drug_target_map.get(smiles)]
    return {
        "target_annotated_rows": int(len(annotated_rows)),
        "target_annotated_drugs": int(len(set(annotated_rows))),
    }


def build_lincs_dataloaders(
    data_path: str | None,
    molecule_path: str | None,
    molecule_feature_path: str | None,
    split_type: str,
    seed: int,
    batch_size: int,
    num_workers: int,
    train_cell_count: str = "None",
    max_fragment_tokens: int = 24,
    fragment_fp_bits: int = 1024,
    fragment_fp_radius: int = 2,
    drug_feature_source: str = "table_then_kpgt",
    kpgt_module: str | None = DEFAULT_KPGT_MODULE,
    kpgt_checkpoint_path: str | None = DEFAULT_KPGT_CHECKPOINT_PATH,
    kpgt_repo_path: str | None = DEFAULT_KPGT_REPO_PATH,
    kpgt_device: str = "cpu",
    kpgt_cache_path: str | None = None,
    gene_num_bins: int = 128,
    max_kpgt_nodes: int = 64,
    kpgt_node_dim: int = 768,
    kpgt_node_cache_path: str | None = None,
    subset_size: int | None = None,
    train_h5: str | None = None,
    valid_h5: str | None = None,
    test_h5: str | None = None,
    export_split_dir: str | None = None,
    fold_id: int | None = None,
    drug_target_map: dict[str, list[int] | dict[str, float]] | None = None,
    cell_label_map: dict[str, int] | None = None,
) -> LincsSplitBundle:
    setup_seed(seed)
    data_path_p, molecule_path_p, molecule_feature_path_p = _resolve_default_paths(
        data_path,
        molecule_path,
        molecule_feature_path,
    )

    lincs_data = load_from_hdf(str(data_path_p))
    train_pair, valid_pair, test_pair = _load_split(
        lincs_data,
        split_type=split_type,
        seed=seed,
        train_cell_count=train_cell_count,
        fold_id=fold_id,
        train_h5=train_h5,
        valid_h5=valid_h5,
        test_h5=test_h5,
    )
    if cell_label_map is None:
        train_cids = sorted({str(v) for v in train_pair["cid"]})
        cell_label_map = {cid: i for i, cid in enumerate(train_cids)}

    with open(molecule_path_p, "rb") as handle:
        idx2smi = pickle.load(handle)
    smi2emb = None
    if drug_feature_source in {"table", "table_then_kpgt"}:
        with open(molecule_feature_path_p, "rb") as handle:
            smi2emb = pickle.load(handle)
    drug_feature_provider = KPGTFeatureProvider(
        precomputed=smi2emb,
        source=drug_feature_source,
        module_ref=kpgt_module,
        checkpoint_path=kpgt_checkpoint_path,
        repo_path=kpgt_repo_path,
        device=kpgt_device,
        cache_path=kpgt_cache_path,
        expected_dim=2304,
    )

    gene_bin_edges = compute_gene_bin_edges(lincs_data["x1"], lincs_data["x2"], gene_num_bins)

    if not kpgt_node_cache_path:
        raise ValueError("kpgt_node_cache_path is required (KPGT per-node/bond feature cache).")
    with open(kpgt_node_cache_path, "rb") as handle:
        node_feat_cache = {str(k): np.asarray(v, dtype=np.float16) for k, v in pickle.load(handle).items()}

    unique_smiles = sorted({str(v) for v in idx2smi.values()})
    fragment_feature_cache = build_fragment_ecfp_cache(
        unique_smiles,
        max_tokens=max_fragment_tokens,
        fp_bits=fragment_fp_bits,
        fp_radius=fragment_fp_radius,
    )

    if export_split_dir:
        export_dir = Path(export_split_dir)
        export_dir.mkdir(parents=True, exist_ok=True)
        save_to_hdf(str(export_dir / "train.h5"), train_pair)
        save_to_hdf(str(export_dir / "valid.h5"), valid_pair)
        save_to_hdf(str(export_dir / "test.h5"), test_pair)
        with open(export_dir / "idx2smi.pickle", "wb") as handle:
            pickle.dump(idx2smi, handle)

    def _make_dataset(pair: dict) -> LincsPerturbationDataset:
        return LincsPerturbationDataset(
            lincs_data,
            pair,
            idx2smi,
            drug_feature_provider,
            fragment_feature_cache=fragment_feature_cache,
            max_fragment_tokens=max_fragment_tokens,
            fragment_fp_bits=fragment_fp_bits,
            fragment_fp_radius=fragment_fp_radius,
            gene_bin_edges=gene_bin_edges,
            node_feat_cache=node_feat_cache,
            max_kpgt_nodes=max_kpgt_nodes,
            kpgt_node_dim=kpgt_node_dim,
            subset_size=subset_size,
            drug_target_map=drug_target_map,
            cell_label_map=cell_label_map,
        )

    train_ds = _make_dataset(train_pair)
    valid_ds = _make_dataset(valid_pair)
    test_ds = _make_dataset(test_pair)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
    )

    return LincsSplitBundle(
        train_loader=train_loader,
        valid_loader=valid_loader,
        test_loader=test_loader,
        split_stats={
            "train": {**_split_stats(train_pair), **_target_coverage_stats(train_pair, drug_target_map or {})},
            "valid": {**_split_stats(valid_pair), **_target_coverage_stats(valid_pair, drug_target_map or {})},
            "test": {**_split_stats(test_pair), **_target_coverage_stats(test_pair, drug_target_map or {})},
            "subset_size_per_split": int(subset_size) if subset_size else None,
            "steps_per_epoch_train": int(math.ceil(len(train_ds) / batch_size)),
            "steps_per_epoch_valid": int(math.ceil(len(valid_ds) / batch_size)),
            "steps_per_epoch_test": int(math.ceil(len(test_ds) / batch_size)),
            "cell_num_classes": int(len(cell_label_map)),
        },
        train_data=train_pair,
        valid_data=valid_pair,
        test_data=test_pair,
    )
