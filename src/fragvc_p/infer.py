from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fragvc_p import (  # noqa: E402
    FragVCPModel,
    FragVCPConfig,
    build_lincs_dataloaders,
    evaluate,
)
from fragvc_p.kpgt import add_kpgt_args, resolve_kpgt_args  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate packaged FragVC-P checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(ROOT / "src" / "fragvc_p" / "weights" / "best_model.pt"),
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--split", type=str, default="test", choices=["train", "valid", "test"])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--out_json", type=str, default=None)
    add_kpgt_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    payload = torch.load(checkpoint_path, map_location="cpu")
    config = FragVCPConfig.from_dict(payload["config"])
    train_args = payload.get("train_args", {})

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    kpgt_args = resolve_kpgt_args(args, train_args=train_args, config=config, device=str(device))
    split_bundle = build_lincs_dataloaders(
        data_path=train_args.get("data_path"),
        molecule_path=train_args.get("molecule_path"),
        molecule_feature_path=train_args.get("molecule_feature_path"),
        split_type=train_args.get("split_data_type", "smiles_split"),
        seed=int(train_args.get("seed", 364039)),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_cell_count=train_args.get("train_cell_count", "None"),
        drug_token_mode="hybrid",
        fragment_tokenizer=getattr(config, "fragment_tokenizer", "hash"),
        drug_token_cache_path=None,
        fragment_cluster_path=train_args.get("fragment_cluster_path")
        if getattr(config, "fragment_tokenizer", "hash") == "cluster"
        else None,
        num_fragment_buckets=config.num_fragment_buckets,
        max_fragment_tokens=config.max_fragment_tokens,
        fragment_fp_bits=getattr(config, "fragment_fp_bits", 1024),
        fragment_fp_radius=getattr(config, "fragment_fp_radius", 2),
        **kpgt_args,
        gene_num_bins=config.gene_num_bins,
        subset_size=None,
        train_h5=train_args.get("train_h5"),
        valid_h5=train_args.get("valid_h5"),
        test_h5=train_args.get("test_h5"),
        export_split_dir=None,
    )

    if args.split == "train":
        loader = split_bundle.train_loader
    elif args.split == "valid":
        loader = split_bundle.valid_loader
    else:
        loader = split_bundle.test_loader

    model = FragVCPModel(config).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()

    metrics = evaluate(model, loader, device)
    output = json.dumps(metrics, indent=2)
    print(output)
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output)


if __name__ == "__main__":
    main()
