from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REPO_PATH = Path(__file__).resolve().parent  # src/fragvc_p/kpgt_runtime
DEFAULT_CHECKPOINT_PATH = DEFAULT_REPO_PATH / "weights" / "base.pth"


class KPGTEmbedder:
    def __init__(
        self,
        checkpoint_path: str | None = None,
        repo_path: str | None = None,
        device: str | None = None,
        config: str = "base",
        batch_size: int = 32,
        work_dir: str | None = None,
        keep_work_dir: bool = False,
    ) -> None:
        self.repo_path = Path(repo_path or os.environ.get("KPGT_REPO_PATH") or DEFAULT_REPO_PATH).resolve()
        self.checkpoint_path = Path(
            checkpoint_path
            or os.environ.get("KPGT_CHECKPOINT_PATH")
            or self.repo_path / "weights" / "base.pth"
        ).resolve()
        self.device_name = device or os.environ.get("KPGT_DEVICE") or "cpu"
        self.config_name = config
        self.batch_size = int(batch_size)
        self.keep_work_dir = keep_work_dir
        self.work_dir = Path(work_dir).resolve() if work_dir else None

        if not self.repo_path.exists():
            raise FileNotFoundError(
                f"KPGT runtime not found at {self.repo_path}; pass --kpgt_repo_path "
                "to a complete KPGT runtime checkout."
            )
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"KPGT checkpoint not found at {self.checkpoint_path}; pass "
                "--kpgt_checkpoint_path to a compatible checkpoint."
            )

        self._loaded = False
        self._model = None
        self._collator = None
        self._config = None
        self._torch = None

    def _load_runtime(self) -> None:
        if self._loaded:
            return
        repo_str = str(self.repo_path)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        import scipy.sparse as sp
        import scipy.stats as scipy_stats
        import torch
        from dgl.data.utils import save_graphs
        import dgl.backend as dgl_backend
        from rdkit import Chem
        from torch.utils.data import DataLoader

        # Legacy alias: newer SciPy renamed gilbrat -> gibrat.
        if not hasattr(scipy_stats, "gilbrat") and hasattr(scipy_stats, "gibrat"):
            scipy_stats.gilbrat = scipy_stats.gibrat

        from src.data.collator import Collator_tune
        from src.data.featurizer import N_ATOM_TYPES, N_BOND_TYPES, Vocab, smiles_to_graph_tune
        from src.data.finetune_dataset import MoleculeDataset
        from src.data.descriptors.rdNormalizedDescriptors import RDKit2DNormalized
        from src.model.light import LiGhTPredictor as LiGhT
        from src.model_config import config_dict

        self._sp = sp
        self._torch = torch
        self._save_graphs = save_graphs
        self._dgl_backend = dgl_backend
        self._Chem = Chem
        self._DataLoader = DataLoader
        self._smiles_to_graph_tune = smiles_to_graph_tune
        self._MoleculeDataset = MoleculeDataset
        self._RDKit2DNormalized = RDKit2DNormalized

        self._config = config_dict[self.config_name]
        device = torch.device(self.device_name if torch.cuda.is_available() and "cuda" in self.device_name else "cpu")
        vocab = Vocab(N_ATOM_TYPES, N_BOND_TYPES)
        self._collator = Collator_tune(self._config["path_length"])
        self._model = LiGhT(
            d_node_feats=self._config["d_node_feats"],
            d_edge_feats=self._config["d_edge_feats"],
            d_g_feats=self._config["d_g_feats"],
            d_hpath_ratio=self._config["d_hpath_ratio"],
            n_mol_layers=self._config["n_mol_layers"],
            path_length=self._config["path_length"],
            n_heads=self._config["n_heads"],
            n_ffn_dense_layers=self._config["n_ffn_dense_layers"],
            input_drop=0,
            attn_drop=0,
            feat_drop=0,
            n_node_types=vocab.vocab_size,
        ).to(device)
        state = torch.load(self.checkpoint_path, map_location=device)
        if isinstance(state, dict) and "model_state" in state:
            state = state["model_state"]
        self._model.load_state_dict({key.replace("module.", ""): value for key, value in state.items()})
        self._model.eval()
        self._device = device
        self._loaded = True

    @staticmethod
    def _dataset_name(smiles: list[str]) -> str:
        digest = hashlib.sha1("\n".join(smiles).encode("utf-8")).hexdigest()[:16]
        return f"fragvc_kpgt_{digest}"

    def _prepare_dataset(self, smiles: list[str]) -> tuple[Path, str]:
        import pandas as pd

        dataset = self._dataset_name(smiles)
        root = self.work_dir or Path(tempfile.mkdtemp(prefix="fragvc_kpgt_"))
        dataset_dir = root / dataset
        dataset_dir.mkdir(parents=True, exist_ok=True)

        df = pd.DataFrame({"smiles": smiles, "label": np.zeros(len(smiles), dtype=np.float32)})
        df.to_csv(dataset_dir / f"{dataset}.csv", index=False)

        graphs = []
        for smi in smiles:
            mol = self._Chem.MolFromSmiles(str(smi))
            if mol is None:
                raise ValueError(f"Invalid SMILES for KPGT: {smi!r}")
            graph = self._smiles_to_graph_tune(
                str(smi),
                max_length=self._config["path_length"],
                n_virtual_nodes=2,
            )
            if graph is None:
                raise ValueError(f"KPGT failed to construct graph for SMILES: {smi!r}")
            graphs.append(graph)

        labels = self._dgl_backend.zerocopy_from_numpy(np.zeros((len(smiles), 1), dtype=np.float32))
        self._save_graphs(str(dataset_dir / f"{dataset}_{self._config['path_length']}.pkl"), graphs, labels={"labels": labels})

        fp_list = []
        for smi in smiles:
            mol = self._Chem.MolFromSmiles(str(smi))
            fp_list.append(list(self._Chem.RDKFingerprint(mol, minPath=1, maxPath=7, fpSize=512)))
        self._sp.save_npz(dataset_dir / "rdkfp1-7_512.npz", self._sp.csc_matrix(np.asarray(fp_list, dtype=np.float32)))

        generator = self._RDKit2DNormalized()
        descriptors = np.asarray([generator.process(str(smi)) for smi in smiles])
        np.savez_compressed(dataset_dir / "molecular_descriptors.npz", md=descriptors[:, 1:].astype(np.float32))
        return root, dataset

    def embed_smiles(self, smiles: list[str]) -> list[np.ndarray]:
        self._load_runtime()
        smiles = [str(smi) for smi in smiles]
        root, dataset = self._prepare_dataset(smiles)
        try:
            mol_dataset = self._MoleculeDataset(root_path=str(root), dataset=dataset, dataset_type=None)
            loader = self._DataLoader(
                mol_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=0,
                drop_last=False,
                collate_fn=self._collator,
            )
            fps_list = []
            torch = self._torch
            with torch.no_grad():
                for batched_data in loader:
                    _, graph, ecfp, md, _ = batched_data
                    graph = graph.to(self._device)
                    ecfp = ecfp.to(self._device)
                    md = md.to(self._device)
                    fps = self._model.generate_fps(graph, ecfp, md)
                    fps_list.extend(fps.detach().cpu().numpy().astype(np.float32))
            return [np.asarray(fp, dtype=np.float32) for fp in fps_list]
        finally:
            if self.work_dir is None and not self.keep_work_dir:
                shutil.rmtree(root, ignore_errors=True)

    def embed_smiles_nodes(self, smiles: list[str], max_nodes: int = 64) -> list[np.ndarray]:
        """Per-molecule (N_i<=max_nodes, 768) bond/triplet node representations."""
        self._load_runtime()
        smiles = [str(smi) for smi in smiles]
        root, dataset = self._prepare_dataset(smiles)
        try:
            mol_dataset = self._MoleculeDataset(root_path=str(root), dataset=dataset, dataset_type=None)
            loader = self._DataLoader(
                mol_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=0,
                drop_last=False,
                collate_fn=self._collator,
            )
            node_list: list[np.ndarray] = []
            torch = self._torch
            with torch.no_grad():
                for batched_data in loader:
                    _, graph, ecfp, md, _ = batched_data
                    graph = graph.to(self._device)
                    ecfp = ecfp.to(self._device)
                    md = md.to(self._device)
                    triplet_h, indicators, batch_num_nodes = self._model.generate_node_feats(graph, ecfp, md)
                    triplet_h = triplet_h.detach().cpu().numpy().astype(np.float32)
                    indicators = indicators.detach().cpu().numpy()
                    offset = 0
                    for n in batch_num_nodes.detach().cpu().numpy().tolist():
                        h = triplet_h[offset : offset + n]
                        ind = indicators[offset : offset + n]
                        nodes = h[ind == 0]
                        if nodes.shape[0] > max_nodes:
                            nodes = nodes[:max_nodes]
                        node_list.append(nodes.astype(np.float32))
                        offset += n
            return node_list
        finally:
            if self.work_dir is None and not self.keep_work_dir:
                shutil.rmtree(root, ignore_errors=True)


def embed_smiles(
    smiles: list[str],
    checkpoint_path: str | None = None,
    repo_path: str | None = None,
    device: str | None = None,
) -> list[np.ndarray]:
    return KPGTEmbedder(
        checkpoint_path=checkpoint_path,
        repo_path=repo_path,
        device=device,
    ).embed_smiles(smiles)


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed SMILES with the official KPGT LiGhT checkpoint.")
    parser.add_argument("--repo_path", type=str, default=None)
    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--work_dir", type=str, default=None)
    args = parser.parse_args()

    payload = json.loads(sys.stdin.read())
    smiles = payload["smiles"]
    embedder = KPGTEmbedder(
        checkpoint_path=args.checkpoint_path,
        repo_path=args.repo_path,
        device=args.device,
        batch_size=args.batch_size,
        work_dir=args.work_dir,
    )
    embeddings = [fp.tolist() for fp in embedder.embed_smiles(smiles)]
    print(json.dumps({"embeddings": embeddings}))


if __name__ == "__main__":
    main()
