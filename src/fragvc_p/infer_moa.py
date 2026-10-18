"""FragVC-P inference on a SMILES subset; dumps per-gene delta_pred/delta_true."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fragvc_p import (
    FragVCPModel,
    FragVCPConfig,
    build_lincs_dataloaders,
    setup_seed,
)
from fragvc_p.kpgt import add_kpgt_args, resolve_kpgt_args


def parse_args():
    p = argparse.ArgumentParser(description="FragVC-P MOA-subset inference")
    p.add_argument("--data_path", type=str, default=None)
    p.add_argument("--molecule_path", type=str, default=None)
    p.add_argument("--molecule_feature_path", type=str, default=None)
    add_kpgt_args(p, source_default="table_then_kpgt")
    p.add_argument("--dev", type=str, default="cuda:0")
    p.add_argument("--seed", type=int, default=364040)
    p.add_argument("--split_data_type", type=str, default="smiles_split")
    p.add_argument("--fold_id", type=int, default=None,
                   help="x41 fold identifier.  The checkpoint must have been trained on the matching fold.")
    p.add_argument("--setting", choices=["cold_drug", "cold_cell"], default=None,
                   help="Strict evaluation setting written to provenance; legacy exports may omit it.")
    p.add_argument("--train_cell_count", type=str, default="None")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--fragment_fp_bits", type=int, default=1024)
    p.add_argument("--fragment_fp_radius", type=int, default=2)
    p.add_argument("--kpgt_node_cache_path", type=str, required=True)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--target_smiles_json", type=str, default="ALL",
                   help="JSON mapping {smiles: label} for the MOA subset, or 'ALL' to keep every sample.")
    p.add_argument("--which_splits", type=str, default="train",
                   help="comma list of splits to scan: train,valid,test")
    p.add_argument("--keep_gene_idx", type=str, default="",
                   help="comma list of gene column indices to keep (default: all 978).")
    p.add_argument("--out_npz", type=str, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    setup_seed(args.seed)
    device = torch.device(args.dev if torch.cuda.is_available() else "cpu")
    kpgt_args = resolve_kpgt_args(args, device=str(device))

    keep_all = args.target_smiles_json.upper() == "ALL"
    if keep_all:
        target, target_set = {}, None
        print(f"target SMILES: ALL | scanning splits: {args.which_splits}", flush=True)
    else:
        target = json.load(open(args.target_smiles_json))
        target_set = set(target.keys())
        print(f"target SMILES: {len(target_set)} | scanning splits: {args.which_splits}", flush=True)
    keep_idx = (
        np.array([int(x) for x in args.keep_gene_idx.split(",") if x.strip()], dtype=int)
        if args.keep_gene_idx.strip() else None
    )

    config = FragVCPConfig()
    config.fragment_fp_bits = int(args.fragment_fp_bits)
    config.fragment_fp_radius = int(args.fragment_fp_radius)
    config.drug_feature_source = kpgt_args["drug_feature_source"]
    config.kpgt_checkpoint_path = kpgt_args["kpgt_checkpoint_path"]
    config.kpgt_repo_path = kpgt_args["kpgt_repo_path"]

    bundle = build_lincs_dataloaders(
        data_path=args.data_path,
        molecule_path=args.molecule_path,
        molecule_feature_path=args.molecule_feature_path,
        split_type=args.split_data_type,
        seed=args.seed,
        fold_id=args.fold_id,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_cell_count=args.train_cell_count,
        max_fragment_tokens=config.max_fragment_tokens,
        fragment_fp_bits=config.fragment_fp_bits,
        fragment_fp_radius=config.fragment_fp_radius,
        **kpgt_args,
        gene_num_bins=config.gene_num_bins,
        max_kpgt_nodes=config.max_kpgt_nodes,
        kpgt_node_dim=config.kpgt_node_dim,
        kpgt_node_cache_path=args.kpgt_node_cache_path,
        subset_size=None,
        train_h5=None,
        valid_h5=None,
        test_h5=None,
        export_split_dir=None,
    )

    model = FragVCPModel(config).to(device)
    payload = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(payload["model_state"])
    model.eval()
    print(f"loaded checkpoint {args.checkpoint} (epoch {payload.get('epoch')})", flush=True)

    loaders = {"train": bundle.train_loader, "valid": bundle.valid_loader, "test": bundle.test_loader}
    want = [s.strip() for s in args.which_splits.split(",") if s.strip()]

    # The previous exporter checked the target membership only *after* every
    # batch had been forwarded.  For a strict fold export this is needlessly
    # expensive: a PLK/HSP90 fold contains only a small subset of its held-out
    # signatures.  Restrict each requested dataset before iteration, while
    # retaining the original H5 row index for later cross-model alignment.
    sig_to_index = {}
    if not keep_all:
        for split in want:
            dataset = loaders[split].dataset
            keep_rows = np.array(
                [str(smiles) in target_set for smiles in dataset.mol_ids], dtype=bool
            )
            dataset.indices = dataset.indices[keep_rows]
            dataset.mol_ids = dataset.mol_ids[keep_rows]
            dataset.cids = dataset.cids[keep_rows]
            dataset.sigs = dataset.sigs[keep_rows]
    for split in want:
        dataset = loaders[split].dataset
        sig_to_index.update({str(sig): int(index) for sig, index in zip(dataset.sigs, dataset.indices)})

    dp_all, dt_all, smi_all, cid_all, sig_all, split_all, index_all = [], [], [], [], [], [], []
    with torch.no_grad():
        for split in want:
            loader = loaders[split]
            kept = 0
            for raw in loader:
                smiles = [str(s) for s in raw["smiles"]]
                if keep_all:
                    idx = np.arange(len(smiles))
                else:
                    mask = np.array([s in target_set for s in smiles])
                    if not mask.any():
                        continue
                    idx = np.where(mask)[0]
                x1 = raw["x1"].to(device, non_blocking=True)
                out = model(
                    x1,
                    raw["drug_feature"].to(device, non_blocking=True),
                    x1_binned=raw["x1_binned"].to(device, non_blocking=True),
                    drug_fragment_features=raw["drug_fragment_features"].to(device, non_blocking=True),
                    drug_node_feats=raw["drug_node_feats"].to(device, non_blocking=True),
                    drug_node_mask=raw["drug_node_mask"].to(device, non_blocking=True),
                )
                delta_pred = out["delta_pred"].detach().cpu().numpy()[idx]
                x2 = raw["x2"].numpy()
                x1c = raw["x1"].numpy()
                delta_true = (x2 - x1c)[idx]
                if keep_idx is not None:
                    delta_pred = delta_pred[:, keep_idx]
                    delta_true = delta_true[:, keep_idx]
                dp_all.append(delta_pred)
                dt_all.append(delta_true)
                smi_all.extend([smiles[i] for i in idx])
                cid_all.extend([str(raw["cid"][i]) for i in idx])
                sig_all.extend([str(raw["sig"][i]) for i in idx])
                index_all.extend([sig_to_index[str(raw["sig"][i])] for i in idx])
                split_all.extend([(args.setting or split)] * len(idx))
                kept += len(idx)
            print(f"  {split}: kept {kept} target samples", flush=True)

    dp = np.concatenate(dp_all, axis=0)
    dt = np.concatenate(dt_all, axis=0)
    labels = np.array([target.get(s, "") for s in smi_all])
    np.savez_compressed(
        args.out_npz,
        delta_pred=dp.astype(np.float32),
        delta_true=dt.astype(np.float32),
        smiles=np.array(smi_all),
        label=labels,
        cid=np.array(cid_all),
        sig=np.array(sig_all),
        split=np.array(split_all),
        fold=np.full(len(sig_all), -1 if args.fold_id is None else args.fold_id, dtype=np.int16),
        dataset_index=np.asarray(index_all, dtype=np.int64),
        keep_gene_idx=(keep_idx if keep_idx is not None else np.arange(dp.shape[1])),
    )
    print(f"saved {dp.shape[0]} samples x {dp.shape[1]} genes -> {args.out_npz}", flush=True)


if __name__ == "__main__":
    main()
