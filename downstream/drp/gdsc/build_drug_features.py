"""Build KPGT drug features (2304-d global + per-bond/triplet node feats) for GDSC SMILES.

FragVC-P consumes three drug inputs; the BRICS/ECFP fragment tokens are cheap and are
computed on the fly at training time, but the two KPGT tensors need the KPGT graph
transformer, so they are cached here once:

  kpgt_emb2304.pkl   {smiles: (2304,) float32}
  kpgt_nodes.pkl     {smiles: (<=64, 768) float16}

Any SMILES already covered by the LINCS caches is copied over instead of recomputed.
KPGT's dgl build on the servers is CPU-only, so this runs on CPU (~80 s / 512 mols).
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT, ROOT / "src"):
    value = str(path)
    if value not in sys.path:
        sys.path.insert(0, value)

from fragvc_p.kpgt_runtime.kpgt_embedder import KPGTEmbedder  # noqa: E402


def canonical(smiles: str) -> str | None:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs_csv", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--kpgt_checkpoint", type=str, required=True)
    p.add_argument("--kpgt_repo", type=str, default=str(ROOT / "src/fragvc_p/kpgt_runtime"))
    p.add_argument("--lincs_emb_table", type=str, default=str(ROOT / "data/LINCS2020/KPGT_emb2304.pickle"))
    p.add_argument("--lincs_node_cache", type=str, default=None)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--max_nodes", type=int, default=64)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_path = out_dir / "kpgt_emb2304.pkl"
    node_path = out_dir / "kpgt_nodes.pkl"

    smiles = sorted(set(pd.read_csv(args.pairs_csv)["smiles"].astype(str)))
    print(f"[drugs] {len(smiles)} unique SMILES", flush=True)

    emb: dict[str, np.ndarray] = pickle.load(open(emb_path, "rb")) if emb_path.exists() else {}
    nodes: dict[str, np.ndarray] = pickle.load(open(node_path, "rb")) if node_path.exists() else {}

    # Reuse the LINCS caches where the molecule is shared (keyed on RDKit canonical form).
    if not emb or not nodes:
        lincs_emb = pickle.load(open(args.lincs_emb_table, "rb")) if Path(args.lincs_emb_table).exists() else {}
        lincs_nodes = (pickle.load(open(args.lincs_node_cache, "rb"))
                       if args.lincs_node_cache and Path(args.lincs_node_cache).exists() else {})
        lincs_emb_c = {}
        for k, v in lincs_emb.items():
            c = canonical(str(k))
            if c:
                lincs_emb_c[c] = np.asarray(v, dtype=np.float32)
        lincs_nodes_c = {}
        for k, v in lincs_nodes.items():
            c = canonical(str(k))
            if c:
                lincs_nodes_c[c] = np.asarray(v, dtype=np.float16)
        hits = 0
        for s in smiles:
            c = canonical(s)
            if c and c in lincs_emb_c and c in lincs_nodes_c:
                emb.setdefault(s, lincs_emb_c[c])
                nodes.setdefault(s, lincs_nodes_c[c])
                hits += 1
        print(f"[reuse] {hits}/{len(smiles)} SMILES reused from the LINCS caches", flush=True)

    todo = [s for s in smiles if s not in emb or s not in nodes]
    print(f"[kpgt] computing {len(todo)} SMILES on {args.device}", flush=True)
    if todo:
        embedder = KPGTEmbedder(
            checkpoint_path=args.kpgt_checkpoint,
            repo_path=args.kpgt_repo,
            device=args.device,
            batch_size=64,
        )
        for i in range(0, len(todo), args.chunk):
            chunk = todo[i : i + args.chunk]
            vecs = embedder.embed_smiles(chunk)
            nds = embedder.embed_smiles_nodes(chunk, max_nodes=args.max_nodes)
            for s, v, nd in zip(chunk, vecs, nds):
                emb[s] = np.asarray(v, dtype=np.float32)
                nodes[s] = np.asarray(nd, dtype=np.float16)
            pickle.dump(emb, open(emb_path, "wb"))
            pickle.dump(nodes, open(node_path, "wb"))
            print(f"  {min(i + args.chunk, len(todo))}/{len(todo)}", flush=True)

    pickle.dump(emb, open(emb_path, "wb"))
    pickle.dump(nodes, open(node_path, "wb"))
    lens = np.array([nodes[s].shape[0] for s in smiles if s in nodes])
    print(f"[done] emb={len(emb)} nodes={len(nodes)} "
          f"node-count P50={np.percentile(lens, 50):.0f} max={lens.max()} "
          f"({(lens >= args.max_nodes).sum()} at cap)", flush=True)


if __name__ == "__main__":
    main()
