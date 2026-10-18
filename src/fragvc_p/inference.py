"""FragVC-P checkpoint loading + delta-profile prediction."""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from . import FragVCPConfig, FragVCPModel
from .data import compute_gene_bin_edges, digitize_expression
from .drug_tokens import (
    PAD_TOKEN_ID,
    smiles_to_fragment_ecfp_features,
    smiles_to_structure_token_ids,
)
from .kpgt import (
    DEFAULT_KPGT_CHECKPOINT_PATH,
    DEFAULT_KPGT_MODULE,
    DEFAULT_KPGT_REPO_PATH,
    KPGTFeatureProvider,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class FragVCPInferencer:
    model: FragVCPModel
    config: FragVCPConfig
    device: torch.device
    drug_feature_provider: KPGTFeatureProvider
    gene_bin_edges: np.ndarray
    cell_baselines: dict[str, np.ndarray]
    landmark_gene_symbols: list[str]

    @torch.inference_mode()
    def predict_delta(
        self,
        smiles_list: Sequence[str],
        cell_line: str,
        *,
        batch_size: int = 32,
        num_workers: int = 0,
    ) -> np.ndarray:
        """Returns shape (len(smiles_list), n_genes) delta_pred."""
        if cell_line not in self.cell_baselines:
            raise KeyError(f"Cell line {cell_line!r} has no x1 baseline.")
        x1_base = np.asarray(self.cell_baselines[cell_line], dtype=np.float32).reshape(-1)
        if x1_base.shape != (self.config.n_genes,):
            raise ValueError(
                f"x1 baseline for {cell_line!r} has shape {x1_base.shape}, "
                f"expected ({self.config.n_genes},)."
            )

        dataset = _ScreeningDataset(
            smiles_list=[str(s) for s in smiles_list],
            x1_base=x1_base,
            gene_bin_edges=self.gene_bin_edges,
            drug_feature_provider=self.drug_feature_provider,
            fragment_tokenizer=getattr(self.config, "fragment_tokenizer", "hash"),
            # The first public checkpoint predates these two serialized config
            # fields; its original defaults were the hashed structure tokenizer
            # with 8192 buckets.
            num_fragment_buckets=getattr(self.config, "num_fragment_buckets", 8192),
            max_fragment_tokens=self.config.max_fragment_tokens,
            fragment_fp_bits=self.config.fragment_fp_bits,
            fragment_fp_radius=self.config.fragment_fp_radius,
            node_feat_cache=getattr(self, "node_feat_cache", None),
            kpgt_node_dim=getattr(self.config, "kpgt_node_dim", 768),
            max_kpgt_nodes=getattr(self.config, "max_kpgt_nodes", 64),
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=False,
        )

        delta_chunks: list[np.ndarray] = []
        for batch in loader:
            model_kwargs = dict(
                x1=batch["x1"].to(self.device, non_blocking=True),
                drug_feature=batch["drug_feature"].to(self.device, non_blocking=True),
                x1_binned=batch["x1_binned"].to(self.device, non_blocking=True),
                drug_fragment_features=batch["drug_fragment_features"].to(self.device, non_blocking=True),
                drug_node_feats=batch["drug_node_feats"].to(self.device, non_blocking=True),
                drug_node_mask=batch["drug_node_mask"].to(self.device, non_blocking=True),
                drug_target_mask=torch.zeros(
                    (batch["x1"].shape[0], self.config.n_genes),
                    dtype=batch["x1"].dtype,
                    device=self.device,
                ),
            )
            try:
                outputs = self.model(**model_kwargs)
            except TypeError as exc:
                # Older checkpoints/models do not expose the optional
                # target-mask argument; inference is otherwise identical.
                if "drug_target_mask" not in str(exc):
                    raise
                model_kwargs.pop("drug_target_mask")
                outputs = self.model(**model_kwargs)
            delta_chunks.append(outputs["delta_pred"].detach().cpu().numpy().astype(np.float32))
        return np.concatenate(delta_chunks, axis=0)


class _ScreeningDataset(Dataset):
    def __init__(
        self,
        smiles_list: Sequence[str],
        x1_base: np.ndarray,
        gene_bin_edges: np.ndarray,
        drug_feature_provider: KPGTFeatureProvider,
        fragment_tokenizer: str,
        num_fragment_buckets: int,
        max_fragment_tokens: int,
        fragment_fp_bits: int,
        fragment_fp_radius: int,
        node_feat_cache: dict | None = None,
        kpgt_node_dim: int = 768,
        max_kpgt_nodes: int = 64,
    ) -> None:
        self.smiles_list = [str(s) for s in smiles_list]
        self.x1_base = x1_base.astype(np.float32)
        self.x1_binned = digitize_expression(self.x1_base, gene_bin_edges)
        self.drug_feature_provider = drug_feature_provider
        self.fragment_tokenizer = fragment_tokenizer
        self.num_fragment_buckets = num_fragment_buckets
        self.max_fragment_tokens = max_fragment_tokens
        self.fragment_fp_bits = fragment_fp_bits
        self.fragment_fp_radius = fragment_fp_radius
        self.node_feat_cache = node_feat_cache or {}
        self.kpgt_node_dim = int(kpgt_node_dim)
        self.max_kpgt_nodes = int(max_kpgt_nodes)

    def __len__(self) -> int:
        return len(self.smiles_list)

    def __getitem__(self, index: int) -> dict:
        smiles = self.smiles_list[index]
        drug_feature = self.drug_feature_provider.get(smiles)
        if self.fragment_tokenizer == "ecfp":
            structure_token_ids = [PAD_TOKEN_ID] * self.max_fragment_tokens
            fragment_features = smiles_to_fragment_ecfp_features(
                smiles,
                max_tokens=self.max_fragment_tokens,
                fp_bits=self.fragment_fp_bits,
                fp_radius=self.fragment_fp_radius,
            )
        else:
            structure_token_ids = smiles_to_structure_token_ids(
                smiles,
                num_buckets=self.num_fragment_buckets,
                max_tokens=self.max_fragment_tokens,
            )
            fragment_features = np.zeros(
                (self.max_fragment_tokens, self.fragment_fp_bits),
                dtype=np.float32,
            ).tolist()
        node_feats = np.zeros((self.max_kpgt_nodes, self.kpgt_node_dim), dtype=np.float32)
        node_mask = np.zeros((self.max_kpgt_nodes,), dtype=bool)
        cached_nodes = self.node_feat_cache.get(smiles)
        if cached_nodes is not None:
            cached_nodes = np.asarray(cached_nodes, dtype=np.float32)[: self.max_kpgt_nodes]
            node_feats[: len(cached_nodes)] = cached_nodes
            node_mask[: len(cached_nodes)] = True
        return {
            "x1": torch.from_numpy(self.x1_base.copy()),
            "x1_binned": torch.from_numpy(self.x1_binned.copy()),
            "drug_feature": torch.from_numpy(np.asarray(drug_feature, dtype=np.float32)),
            "drug_token_ids": torch.tensor(structure_token_ids, dtype=torch.long),
            "drug_fragment_features": torch.tensor(fragment_features, dtype=torch.float32),
            "drug_node_feats": torch.from_numpy(node_feats),
            "drug_node_mask": torch.from_numpy(node_mask),
        }


def _load_cell_baselines(modz_x1_path: str | Path) -> dict[str, np.ndarray]:
    with open(modz_x1_path, "rb") as handle:
        raw = pickle.load(handle)
    return {str(k): np.asarray(v, dtype=np.float32).reshape(-1) for k, v in raw.items()}


def _load_landmark_symbols(landmark_csv: str | Path) -> list[str]:
    df = pd.read_csv(landmark_csv)
    return [str(s).upper() for s in df["gene_symbol"].tolist()]


def _compute_gene_bin_edges(processed_h5_path: str | Path, num_bins: int, mode: str = "equal_freq") -> np.ndarray:
    # Reproduce the exact bin edges that FragVC-P training used (mode from checkpoint config).
    with h5py.File(processed_h5_path, "r") as handle:
        x1 = handle["x1"][:]
        x2 = handle["x2"][:]
    try:
        return compute_gene_bin_edges(x1, x2, num_bins, mode=mode)
    except TypeError as exc:
        # Older FragVC-P data modules only expose the historical equal-frequency
        # signature; the checkpoint used for the disease application was trained
        # with that behavior.
        if "unexpected keyword argument 'mode'" not in str(exc):
            raise
        return compute_gene_bin_edges(x1, x2, num_bins)


def load_inferencer(
    *,
    checkpoint_path: str | Path,
    device: str = "cpu",
    drug_feature_source: str = "table_then_kpgt",
    kpgt_table_path: str | Path | None = None,
    kpgt_module: str | None = DEFAULT_KPGT_MODULE,
    kpgt_checkpoint_path: str | None = None,
    kpgt_repo_path: str | None = None,
    kpgt_cache_path: str | Path | None = None,
    modz_x1_path: str | Path | None = None,
    landmark_csv: str | Path | None = None,
    processed_h5_path: str | Path | None = None,
) -> FragVCPInferencer:
    payload = torch.load(Path(checkpoint_path), map_location="cpu")
    config = FragVCPConfig.from_dict(payload["config"])
    torch_device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    model = FragVCPModel(config).to(torch_device)
    model.load_state_dict(payload["model_state"])
    model.eval()

    landmark_path = Path(landmark_csv) if landmark_csv else PROJECT_ROOT / "data" / "LINCS2020" / "landmark_geneinfo.csv"
    landmark_symbols = _load_landmark_symbols(landmark_path)
    if len(landmark_symbols) != config.n_genes:
        raise ValueError(
            f"landmark_geneinfo has {len(landmark_symbols)} rows, expected {config.n_genes}."
        )

    h5_path = Path(processed_h5_path) if processed_h5_path else PROJECT_ROOT / "data" / "LINCS2020" / "processed_data.h5"
    gene_bin_edges = _compute_gene_bin_edges(h5_path, config.gene_num_bins, mode=getattr(config, "gene_bin_mode", "equal_freq"))

    modz_path = Path(modz_x1_path) if modz_x1_path else PROJECT_ROOT / "data" / "modz_x1.pickle"
    cell_baselines = _load_cell_baselines(modz_path)

    smi2emb = None
    if drug_feature_source in {"table", "table_then_kpgt"}:
        kpgt_table = Path(kpgt_table_path) if kpgt_table_path else PROJECT_ROOT / "data" / "LINCS2020" / "KPGT_emb2304.pickle"
        if kpgt_table.exists():
            with open(kpgt_table, "rb") as handle:
                smi2emb = pickle.load(handle)

    drug_feature_provider = KPGTFeatureProvider(
        precomputed=smi2emb,
        source=drug_feature_source,
        module_ref=kpgt_module or DEFAULT_KPGT_MODULE,
        checkpoint_path=str(kpgt_checkpoint_path) if kpgt_checkpoint_path else DEFAULT_KPGT_CHECKPOINT_PATH,
        repo_path=str(kpgt_repo_path) if kpgt_repo_path else DEFAULT_KPGT_REPO_PATH,
        device=str(torch_device),
        cache_path=str(kpgt_cache_path) if kpgt_cache_path else None,
        expected_dim=config.drug_feature_dim,
    )

    node_cache = {}
    node_cache_path = train_args.get("kpgt_node_cache_path")
    if node_cache_path and Path(node_cache_path).exists():
        with open(node_cache_path, "rb") as handle:
            node_cache = pickle.load(handle)
    inferencer = FragVCPInferencer(
        model=model,
        config=config,
        device=torch_device,
        drug_feature_provider=drug_feature_provider,
        gene_bin_edges=gene_bin_edges,
        cell_baselines=cell_baselines,
        landmark_gene_symbols=landmark_symbols,
    )
    inferencer.node_feat_cache = node_cache
    return inferencer
