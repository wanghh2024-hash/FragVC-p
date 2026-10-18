"""BRICS fragment clustering by Morgan/Tanimoto similarity (Butina)."""
from __future__ import annotations

import pickle
import re
from collections import Counter
from pathlib import Path

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem, BRICS
    from rdkit.ML.Cluster import Butina
except Exception:  # pragma: no cover
    Chem = None
    DataStructs = None
    AllChem = None
    BRICS = None
    Butina = None


_DUMMY_PATTERN = re.compile(r"\[\d+\*\]")


def strip_brics_dummy(frag_smi: str) -> str:
    """Remove BRICS dummy atom labels so equivalent fragments collapse."""
    cleaned = _DUMMY_PATTERN.sub("[*]", frag_smi)
    if Chem is None:
        return cleaned
    mol = Chem.MolFromSmiles(cleaned)
    if mol is None:
        return cleaned
    return Chem.MolToSmiles(mol, canonical=True)


def get_morgan_fp(smi: str, radius: int = 2, n_bits: int = 1024):
    if Chem is None:
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)


def collect_fragments(smiles_list: list[str]) -> Counter:
    """BRICS-decompose every drug, count canonicalized fragments."""
    if Chem is None:
        raise RuntimeError("RDKit not available")
    counter: Counter = Counter()
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        frags = BRICS.BRICSDecompose(mol)
        for frag in frags:
            counter[strip_brics_dummy(frag)] += 1
    return counter


def cluster_fragments(
    fragment_counter: Counter,
    min_count: int = 2,
    dist_thresh: float = 0.35,
    fp_radius: int = 2,
    fp_bits: int = 1024,
) -> dict:
    """Run Butina clustering on Morgan/Tanimoto distances."""
    if Chem is None:
        raise RuntimeError("RDKit not available")

    frags_kept = [(smi, c) for smi, c in fragment_counter.items() if c >= min_count]
    fps, smis, counts = [], [], []
    for smi, c in frags_kept:
        fp = get_morgan_fp(smi, radius=fp_radius, n_bits=fp_bits)
        if fp is None:
            continue
        fps.append(fp)
        smis.append(smi)
        counts.append(c)

    n = len(fps)
    if n == 0:
        return {
            "frag_to_cluster": {},
            "cluster_reps": {},
            "cluster_members": {},
            "meta": {"num_fragments": 0, "num_clusters": 0},
        }

    dists = []
    for i in range(n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend(1.0 - s for s in sims)

    clusters = Butina.ClusterData(dists, n, distThresh=dist_thresh, isDistData=True)

    frag_to_cluster: dict[str, int] = {}
    cluster_reps: dict[int, str] = {}
    cluster_members: dict[int, list] = {}
    for cid, idx_tuple in enumerate(clusters):
        members = [(smis[i], counts[i]) for i in idx_tuple]
        rep = max(members, key=lambda x: x[1])[0]
        cluster_reps[cid] = rep
        cluster_members[cid] = members
        for smi, _ in members:
            frag_to_cluster[smi] = cid

    return {
        "frag_to_cluster": frag_to_cluster,
        "cluster_reps": cluster_reps,
        "cluster_members": cluster_members,
        "meta": {
            "num_fragments": n,
            "num_clusters": len(clusters),
            "min_count": min_count,
            "dist_thresh": dist_thresh,
            "fp_radius": fp_radius,
            "fp_bits": fp_bits,
        },
    }


def save_cluster_map(cluster_map: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(cluster_map, f)


def load_cluster_map(path: str | Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def assign_cluster_with_fallback(
    frag_smi: str,
    cluster_map: dict,
    fallback_max_dist: float = 0.5,
    fp_cache: dict | None = None,
) -> int | None:
    """Return a cluster id by direct lookup or nearest representative fallback."""
    if Chem is None:
        return None
    canonical = strip_brics_dummy(frag_smi)
    direct = cluster_map["frag_to_cluster"].get(canonical)
    if direct is not None:
        return direct

    query_fp = get_morgan_fp(canonical)
    if query_fp is None:
        return None

    best_cid, best_dist = None, 1.0
    for cid, rep_smi in cluster_map["cluster_reps"].items():
        if fp_cache is not None and cid in fp_cache:
            rep_fp = fp_cache[cid]
        else:
            rep_fp = get_morgan_fp(rep_smi)
            if fp_cache is not None and rep_fp is not None:
                fp_cache[cid] = rep_fp
        if rep_fp is None:
            continue
        sim = DataStructs.TanimotoSimilarity(query_fp, rep_fp)
        dist = 1.0 - sim
        if dist < best_dist:
            best_dist = dist
            best_cid = cid

    return best_cid if best_dist <= fallback_max_dist else None
