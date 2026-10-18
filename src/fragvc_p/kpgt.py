from __future__ import annotations

import atexit
import importlib
import importlib.util
import os
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
KPGT_RUNTIME_ROOT = PROJECT_ROOT / "src" / "fragvc_p" / "kpgt_runtime"
DEFAULT_KPGT_MODULE = str(KPGT_RUNTIME_ROOT / "kpgt_embedder.py")
DEFAULT_KPGT_REPO_PATH = str(KPGT_RUNTIME_ROOT)
DEFAULT_KPGT_CHECKPOINT_PATH = str(KPGT_RUNTIME_ROOT / "weights" / "base.pth")


class KPGTEmbeddingError(RuntimeError):
    pass


def add_kpgt_args(parser, source_default: str | None = None) -> None:
    parser.add_argument(
        "--drug_feature_source",
        type=str,
        default=source_default,
        choices=["table", "kpgt", "table_then_kpgt"],
        help="Drug feature source.",
    )
    parser.add_argument("--kpgt_module", type=str, default=None)
    parser.add_argument("--kpgt_checkpoint_path", type=str, default=None)
    parser.add_argument("--kpgt_repo_path", type=str, default=None)
    parser.add_argument("--kpgt_device", type=str, default=None)
    parser.add_argument("--kpgt_cache_path", type=str, default=None)


def resolve_kpgt_args(
    args,
    train_args: dict | None = None,
    config: Any | None = None,
    device: str | None = None,
) -> dict:
    train_args = train_args or {}
    source = (
        getattr(args, "drug_feature_source", None)
        or train_args.get("drug_feature_source")
        or getattr(config, "drug_feature_source", "table_then_kpgt")
    )
    return {
        "drug_feature_source": source,
        "kpgt_module": getattr(args, "kpgt_module", None) or train_args.get("kpgt_module") or DEFAULT_KPGT_MODULE,
        "kpgt_checkpoint_path": (
            getattr(args, "kpgt_checkpoint_path", None)
            or train_args.get("kpgt_checkpoint_path")
            or getattr(config, "kpgt_checkpoint_path", None)
            or DEFAULT_KPGT_CHECKPOINT_PATH
        ),
        "kpgt_repo_path": (
            getattr(args, "kpgt_repo_path", None)
            or train_args.get("kpgt_repo_path")
            or getattr(config, "kpgt_repo_path", None)
            or DEFAULT_KPGT_REPO_PATH
        ),
        "kpgt_device": getattr(args, "kpgt_device", None) or train_args.get("kpgt_device") or device or "cpu",
        "kpgt_cache_path": getattr(args, "kpgt_cache_path", None) or train_args.get("kpgt_cache_path"),
    }


def _as_embedding_array(value: Any, expected_dim: int) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32)
    if arr.shape != (expected_dim,):
        raise KPGTEmbeddingError(f"KPGT embedding shape must be ({expected_dim},), got {arr.shape}.")
    if not np.isfinite(arr).all():
        raise KPGTEmbeddingError("KPGT embedding contains NaN or inf values.")
    return arr


def _load_module(module_ref: str):
    path = Path(module_ref)
    if path.exists():
        module_name = f"_fragvc_p_kpgt_runtime_{abs(hash(str(path.resolve())))}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise KPGTEmbeddingError(f"Cannot import KPGT module from {module_ref}.")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module
    return importlib.import_module(module_ref)


class RuntimeKPGTEmbedder:
    def __init__(
        self,
        module_ref: str,
        checkpoint_path: str,
        repo_path: str,
        device: str = "cpu",
        expected_dim: int = 2304,
    ) -> None:
        self.module_ref = module_ref
        self.checkpoint_path = checkpoint_path
        self.repo_path = repo_path
        self.device = device
        self.expected_dim = expected_dim
        self._embedder = None

    def _get_embedder(self):
        if self._embedder is not None:
            return self._embedder
        module = _load_module(self.module_ref)
        if not hasattr(module, "KPGTEmbedder"):
            raise KPGTEmbeddingError(f"KPGT module {self.module_ref!r} must expose KPGTEmbedder.")
        self._embedder = module.KPGTEmbedder(
            checkpoint_path=self.checkpoint_path,
            repo_path=self.repo_path,
            device=self.device,
        )
        return self._embedder

    def embed_smiles(self, smiles: list[str]) -> list[np.ndarray]:
        values = self._get_embedder().embed_smiles(smiles)
        if len(values) != len(smiles):
            raise KPGTEmbeddingError(f"KPGT returned {len(values)} embeddings for {len(smiles)} SMILES.")
        return [_as_embedding_array(value, self.expected_dim) for value in values]


class KPGTFeatureProvider:
    def __init__(
        self,
        precomputed: dict | None,
        source: str = "table_then_kpgt",
        module_ref: str | None = None,
        checkpoint_path: str | None = None,
        repo_path: str | None = None,
        device: str = "cpu",
        cache_path: str | None = None,
        expected_dim: int = 2304,
    ) -> None:
        if source not in {"table", "kpgt", "table_then_kpgt"}:
            raise ValueError(f"Unsupported drug feature source: {source}")
        self.precomputed = precomputed or {}
        self.source = source
        self.expected_dim = expected_dim
        self.cache_path = Path(cache_path) if cache_path else None
        self.runtime_cache = self._load_cache()
        self._cache_dirty = False
        self._atexit_registered = False
        self.runtime = None

        if source in {"kpgt", "table_then_kpgt"} and module_ref:
            self.runtime = RuntimeKPGTEmbedder(
                module_ref=module_ref,
                checkpoint_path=checkpoint_path or DEFAULT_KPGT_CHECKPOINT_PATH,
                repo_path=repo_path or DEFAULT_KPGT_REPO_PATH,
                device=device,
                expected_dim=expected_dim,
            )

    def _load_cache(self) -> dict[str, np.ndarray]:
        if not self.cache_path or not self.cache_path.exists():
            return {}
        with open(self.cache_path, "rb") as handle:
            loaded = pickle.load(handle)
        return {str(key): _as_embedding_array(value, self.expected_dim) for key, value in loaded.items()}

    def _mark_cache_dirty(self) -> None:
        if self.cache_path is None:
            return
        self._cache_dirty = True
        if not self._atexit_registered:
            atexit.register(self.flush_cache)
            self._atexit_registered = True

    def flush_cache(self) -> None:
        if not self.cache_path or not self._cache_dirty:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        merged = {}
        if self.cache_path.exists():
            with open(self.cache_path, "rb") as handle:
                merged = pickle.load(handle)
        merged.update(self.runtime_cache)
        tmp_path = self.cache_path.with_name(f"{self.cache_path.name}.{os.getpid()}.tmp")
        with open(tmp_path, "wb") as handle:
            pickle.dump(merged, handle)
        os.replace(tmp_path, self.cache_path)
        self._cache_dirty = False

    def _from_table(self, smiles: str) -> np.ndarray | None:
        if smiles not in self.precomputed:
            return None
        return _as_embedding_array(self.precomputed[smiles], self.expected_dim)

    def _from_runtime(self, smiles: str) -> np.ndarray:
        if smiles in self.runtime_cache:
            return self.runtime_cache[smiles]
        if self.runtime is None:
            raise KPGTEmbeddingError(
                f"SMILES {smiles!r} is not available in the KPGT table and no KPGT runtime is configured."
            )
        embedding = self.runtime.embed_smiles([smiles])[0]
        self.runtime_cache[smiles] = embedding
        self._mark_cache_dirty()
        return embedding

    def get(self, smiles: str) -> np.ndarray:
        smiles = str(smiles)
        if self.source == "table":
            embedding = self._from_table(smiles)
            if embedding is None:
                raise KPGTEmbeddingError(f"SMILES {smiles!r} is missing from the precomputed KPGT table.")
            return embedding
        if self.source == "table_then_kpgt":
            embedding = self._from_table(smiles)
            if embedding is not None:
                return embedding
        return self._from_runtime(smiles)
