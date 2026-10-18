from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np

from .fragment_cluster import assign_cluster_with_fallback, load_cluster_map, strip_brics_dummy

try:
    from rdkit import Chem
    from rdkit import DataStructs
    from rdkit import RDLogger
    from rdkit.Chem import AllChem, BRICS
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog("rdApp.*")
except Exception:  # pragma: no cover
    Chem = None
    DataStructs = None
    RDLogger = None
    AllChem = None
    BRICS = None
    MurckoScaffold = None


PAD_TOKEN_ID = 0
UNK_TOKEN_ID = 1
CLUSTER_TOKEN_OFFSET = 2  # 0=PAD, 1=UNK, cluster_id starts at 2.


def _stable_bucket(text: str, num_buckets: int) -> int:
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return 2 + (int(digest, 16) % num_buckets)


def smiles_to_structure_token_ids(
    smiles: str,
    num_buckets: int = 8192,
    max_tokens: int = 24,
) -> list[int]:
    if max_tokens <= 0:
        return []
    if Chem is None:
        return [UNK_TOKEN_ID] + [PAD_TOKEN_ID] * (max_tokens - 1)

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [UNK_TOKEN_ID] + [PAD_TOKEN_ID] * (max_tokens - 1)

    tokens: list[int] = []
    # Murcko/BRICS raise on some exotic inputs; fall back to the canonical token.
    scaffold = ""
    if MurckoScaffold is not None:
        try:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        except Exception:
            scaffold = ""
    if scaffold:
        tokens.append(_stable_bucket(f"scaffold::{scaffold}", num_buckets))

    if BRICS is not None:
        try:
            frags = sorted(BRICS.BRICSDecompose(mol))
        except Exception:
            frags = []
        for frag in frags:
            tokens.append(_stable_bucket(f"fragment::{frag}", num_buckets))

    if not tokens:
        canonical = Chem.MolToSmiles(mol, canonical=True)
        tokens.append(_stable_bucket(f"molecule::{canonical}", num_buckets))

    tokens = tokens[:max_tokens]
    if len(tokens) < max_tokens:
        tokens.extend([PAD_TOKEN_ID] * (max_tokens - len(tokens)))
    return tokens


def smiles_to_structure_token_texts(
    smiles: str,
    max_tokens: int = 24,
) -> list[str]:
    if max_tokens <= 0:
        return []
    if Chem is None:
        return ["UNK"] + ["PAD"] * (max_tokens - 1)

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ["UNK"] + ["PAD"] * (max_tokens - 1)

    texts: list[str] = []
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) if MurckoScaffold is not None else ""
    if scaffold:
        texts.append(f"scaffold::{scaffold}")

    if BRICS is not None:
        frags = sorted(BRICS.BRICSDecompose(mol))
        for frag in frags:
            texts.append(f"fragment::{frag}")

    if not texts:
        canonical = Chem.MolToSmiles(mol, canonical=True)
        texts.append(f"molecule::{canonical}")

    texts = texts[:max_tokens]
    if len(texts) < max_tokens:
        texts.extend(["PAD"] * (max_tokens - len(texts)))
    return texts


def build_structure_token_cache(
    smiles_list: list[str],
    num_buckets: int = 8192,
    max_tokens: int = 24,
) -> dict[str, list[int]]:
    cache = {}
    for smiles in smiles_list:
        cache[str(smiles)] = smiles_to_structure_token_ids(
            str(smiles),
            num_buckets=num_buckets,
            max_tokens=max_tokens,
        )
    return cache


def save_structure_token_cache(cache: dict[str, list[int]], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as handle:
        pickle.dump(cache, handle)


def load_structure_token_cache(cache_path: str | Path) -> dict[str, list[int]]:
    with open(cache_path, "rb") as handle:
        return pickle.load(handle)


def _morgan_fp_array(smiles: str, fp_bits: int = 1024, fp_radius: int = 2) -> np.ndarray:
    arr = np.zeros((fp_bits,), dtype=np.float32)
    if Chem is None or AllChem is None or DataStructs is None:
        return arr
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return arr
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=fp_radius, nBits=fp_bits)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def smiles_to_fragment_ecfp_features(
    smiles: str,
    max_tokens: int = 24,
    fp_bits: int = 1024,
    fp_radius: int = 2,
) -> np.ndarray:
    """Per-fragment ECFP/Morgan features, shape (max_tokens, fp_bits) float32.

    Returns a float32 numpy array (not a Python list) so the precomputed cache
    stays compact -- ~0.8 GB for the LINCS compound set instead of ~5 GB of
    boxed Python floats. Callers wrap the result in ``torch.tensor`` downstream.
    """
    features = np.zeros((max_tokens, fp_bits), dtype=np.float32)
    if max_tokens <= 0:
        return features
    if Chem is None:
        return features

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return features

    fragments: list[str] = []
    if BRICS is not None:
        fragments = [strip_brics_dummy(frag) for frag in sorted(BRICS.BRICSDecompose(mol))]
    if not fragments:
        fragments = [Chem.MolToSmiles(mol, canonical=True)]

    for idx, frag in enumerate(fragments[:max_tokens]):
        features[idx] = _morgan_fp_array(frag, fp_bits=fp_bits, fp_radius=fp_radius)
    return features


def build_fragment_ecfp_cache(
    smiles_list: list[str],
    max_tokens: int = 24,
    fp_bits: int = 1024,
    fp_radius: int = 2,
) -> dict[str, np.ndarray]:
    cache = {}
    for smiles in smiles_list:
        cache[str(smiles)] = smiles_to_fragment_ecfp_features(
            str(smiles),
            max_tokens=max_tokens,
            fp_bits=fp_bits,
            fp_radius=fp_radius,
        )
    return cache


def smiles_to_cluster_token_ids(
    smiles: str,
    cluster_map: dict,
    max_tokens: int = 24,
    fallback_max_dist: float = 0.5,
    fp_cache: dict | None = None,
) -> list[int]:
    if max_tokens <= 0:
        return []
    if Chem is None:
        return [UNK_TOKEN_ID] + [PAD_TOKEN_ID] * (max_tokens - 1)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [UNK_TOKEN_ID] + [PAD_TOKEN_ID] * (max_tokens - 1)

    tokens: list[int] = []
    if BRICS is not None:
        for frag in sorted(BRICS.BRICSDecompose(mol)):
            cid = assign_cluster_with_fallback(
                frag,
                cluster_map,
                fallback_max_dist=fallback_max_dist,
                fp_cache=fp_cache,
            )
            tokens.append(UNK_TOKEN_ID if cid is None else CLUSTER_TOKEN_OFFSET + cid)
    if not tokens:
        tokens.append(UNK_TOKEN_ID)
    tokens = tokens[:max_tokens]
    if len(tokens) < max_tokens:
        tokens.extend([PAD_TOKEN_ID] * (max_tokens - len(tokens)))
    return tokens


def smiles_to_cluster_token_texts(
    smiles: str,
    cluster_map: dict,
    max_tokens: int = 24,
    fallback_max_dist: float = 0.5,
    fp_cache: dict | None = None,
) -> list[str]:
    if max_tokens <= 0:
        return []
    if Chem is None:
        return ["UNK"] + ["PAD"] * (max_tokens - 1)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ["UNK"] + ["PAD"] * (max_tokens - 1)

    texts: list[str] = []
    if BRICS is not None:
        for frag in sorted(BRICS.BRICSDecompose(mol)):
            cid = assign_cluster_with_fallback(
                frag,
                cluster_map,
                fallback_max_dist=fallback_max_dist,
                fp_cache=fp_cache,
            )
            if cid is None:
                texts.append("UNK")
            else:
                rep = cluster_map["cluster_reps"].get(cid, "UNK")
                texts.append(f"cluster_{cid}::{rep}")
    if not texts:
        texts.append("UNK")
    texts = texts[:max_tokens]
    if len(texts) < max_tokens:
        texts.extend(["PAD"] * (max_tokens - len(texts)))
    return texts


def build_cluster_token_cache(
    smiles_list: list[str],
    cluster_map: dict,
    max_tokens: int = 24,
    fallback_max_dist: float = 0.5,
) -> dict[str, list[int]]:
    fp_cache: dict = {}
    cache = {}
    for smi in smiles_list:
        cache[str(smi)] = smiles_to_cluster_token_ids(
            str(smi),
            cluster_map,
            max_tokens=max_tokens,
            fallback_max_dist=fallback_max_dist,
            fp_cache=fp_cache,
        )
    return cache
