import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fragvc_p import (
    FragVCPModel,
    FragVCPConfig,
    build_lincs_dataloaders,
    evaluate,
    setup_seed,
    train_model,
)
from fragvc_p.kpgt import add_kpgt_args, resolve_kpgt_args


# Ablation presets. Each entry removes or replaces exactly one semantic component
# of the model; "none" is the frozen base model. `config` keys override
# FragVCPConfig fields, `train` keys override training hyperparameters.
ABLATION_PRESETS: dict[str, dict[str, dict]] = {
    "none": {},
    # Formal ablations reported in Table 7.
    "multi_granular_only": {"config": {"drug_token_mode": "local_only"}},  # w/o pooled global drug token
    "B_cell_global_vector": {"config": {"cell_repr_mode": "global_vector"}},  # w/o gene-level tokenization
    "D_direct_x2": {"config": {"predict_mode": "direct"}},                 # w/o residual delta modeling
    "E_no_corr_loss": {"train": {"delta_corr_weight": 0.0}},               # w/o correlation loss term
    "ctrl_drug_blind": {"config": {"drug_blind": True}},
}


def parse_args():
    parser = argparse.ArgumentParser(description="Train FragVC-P Transformer on LINCS2020")
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--molecule_path", type=str, default=None)
    parser.add_argument("--molecule_feature_path", type=str, default=None)
    add_kpgt_args(parser, source_default="table_then_kpgt")
    parser.add_argument("--dev", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=364039)
    parser.add_argument("--split_data_type", type=str, default="smiles_split")
    parser.add_argument("--fold_id", type=int, default=None,
                        help="Fold index 0..4 for cells_split (proper 5-fold CV over cell lines).")
    parser.add_argument("--train_cell_count", type=str, default="None")
    parser.add_argument("--train_h5", type=str, default=None)
    parser.add_argument("--valid_h5", type=str, default=None)
    parser.add_argument("--test_h5", type=str, default=None)
    parser.add_argument("--fragment_fp_bits", type=int, default=1024)
    parser.add_argument("--fragment_fp_radius", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--n_epochs", type=int, default=25)
    # lr is tuned for batch_size=32; sqrt-scale it if you change the batch size.
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--x1_weight", type=float, default=0.1)
    parser.add_argument("--delta_weight", type=float, default=1.0)
    parser.add_argument("--delta_corr_weight", type=float, default=0.8)
    parser.add_argument(
        "--corr_reliability_threshold",
        type=float,
        default=0.0,
        help="Downweight PCC loss below this true-delta RMS; 0 disables reliability weighting.",
    )
    parser.add_argument("--corr_reliability_floor", type=float, default=0.25)
    parser.add_argument("--model_select_metric", type=str, default="valid_xdeg_pearson")
    parser.add_argument("--fast_valid", action="store_true",
                        help="Per-epoch validation computes only PCC/P@20 (skips the scipy spearman loops).")
    parser.add_argument("--min_epochs", type=int, default=20)
    parser.add_argument("--early_stop_patience", type=int, default=10)
    parser.add_argument("--early_stop_min_delta", type=float, default=5e-5)
    parser.add_argument(
        "--ablation",
        type=str,
        default="none",
        choices=sorted(ABLATION_PRESETS),
        help="Ablation preset; 'none' is the full model. Overrides the matching config/training fields.",
    )
    parser.add_argument("--subset_size", type=int, default=None)
    parser.add_argument("--export_split_dir", type=str, default=None)
    parser.add_argument("--out_tag", type=str, default="")
    parser.add_argument(
        "--kpgt_node_cache_path",
        type=str,
        default=None,
        help="Path to the KPGT per-node/bond feature cache (required).",
    )
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument(
        "--export_eval_details",
        action="store_true",
        help="Save all detailed evaluation metrics during evaluation.",
    )
    parser.add_argument(
        "--export_sample_metrics",
        action="store_true",
        help="Save per-sample metrics during evaluation.",
    )
    parser.add_argument(
        "--export_gene_metrics",
        action="store_true",
        help="Save per-gene Wasserstein/MMD distribution metrics during evaluation.",
    )
    parser.add_argument(
        "--skip_distribution_metrics",
        action="store_true",
        help="Skip aggregate Wasserstein/MMD computation during evaluation.",
    )
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--resume_last", action="store_true")
    parser.add_argument("--out_dir", type=str, default=None, help="Base output dir (default: <repo>/result).")
    parser.add_argument(
        "--data_parallel",
        action="store_true",
        help="Opt in to multi-GPU DataParallel across all visible CUDA devices "
        "(default off = single card). When enabled with a larger --batch_size, sqrt-scale --learning_rate.",
    )
    return parser.parse_args()


def build_output_dir(args) -> Path:
    run_name = args.out_tag or "fragvcp_model"
    base = Path(args.out_dir) if args.out_dir else ROOT / "result"
    out_dir = base / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def main():
    args = parse_args()
    if args.eval_only and not args.checkpoint:
        raise ValueError("--eval_only requires an explicit --checkpoint")
    if args.eval_only and not Path(args.checkpoint).is_file():
        raise FileNotFoundError(f"Evaluation checkpoint not found: {args.checkpoint}")
    if args.corr_reliability_threshold < 0.0:
        raise ValueError("--corr_reliability_threshold must be non-negative")
    if not 0.0 < args.corr_reliability_floor <= 1.0:
        raise ValueError("--corr_reliability_floor must be in (0, 1]")
    setup_seed(args.seed)
    device = torch.device(args.dev if torch.cuda.is_available() else "cpu")
    kpgt_args = resolve_kpgt_args(args, device=str(device))
    train_args = {**vars(args), **kpgt_args}
    out_dir = build_output_dir(args)

    config = FragVCPConfig()
    config.fragment_fp_bits = int(args.fragment_fp_bits)
    config.fragment_fp_radius = int(args.fragment_fp_radius)
    config.drug_feature_source = kpgt_args["drug_feature_source"]
    config.kpgt_checkpoint_path = kpgt_args["kpgt_checkpoint_path"]
    config.kpgt_repo_path = kpgt_args["kpgt_repo_path"]

    preset = ABLATION_PRESETS[args.ablation]
    for key, value in preset.get("config", {}).items():
        setattr(config, key, value)
    for key, value in preset.get("train", {}).items():
        setattr(args, key, value)
        train_args[key] = value
    if args.ablation != "none":
        print(f"[ablation] preset={args.ablation} overrides={preset}", flush=True)
    split_bundle = build_lincs_dataloaders(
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
        subset_size=args.subset_size,
        train_h5=args.train_h5,
        valid_h5=args.valid_h5,
        test_h5=args.test_h5,
        export_split_dir=args.export_split_dir,
    )
    model = FragVCPModel(config).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] ablation={args.ablation} params={n_params/1e6:.2f}M", flush=True)

    metadata = {
        "created_at": datetime.utcnow().isoformat() + "Z",
        "script": "src/fragvc_p/train.py",
        "args": train_args,
        "config": config.to_dict(),
        "ablation": args.ablation,
        "n_params": int(n_params),
        "split_stats": split_bundle.split_stats,
    }

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else out_dir / "last_model.pt"
    start_epoch = 0
    optimizer_state = None
    scheduler_state = None
    resumed_from = None
    if (args.checkpoint or args.resume_last) and checkpoint_path.exists():
        payload = torch.load(checkpoint_path, map_location="cpu")
        missing, unexpected = model.load_state_dict(payload["model_state"], strict=False)
        if missing or unexpected:
            print(f"[checkpoint] missing={missing} unexpected={unexpected}", flush=True)
        # Adaptation stages restart with a fresh optimizer over their
        # restricted parameter set; the source checkpoint supplies weights only.
        if config.adaptation_mode == "none":
            optimizer_state = payload.get("optimizer_state")
            scheduler_state = payload.get("scheduler_state")
            start_epoch = int(payload.get("epoch", -1)) + 1
        resumed_from = str(checkpoint_path)

    # Opt-in multi-GPU; checkpoints are saved unwrapped so they load single-device.
    if args.data_parallel and device.type == "cuda" and torch.cuda.device_count() > 1:
        print(f"Using DataParallel across {torch.cuda.device_count()} GPUs.", flush=True)
        model = torch.nn.DataParallel(model)

    if resumed_from:
        metadata["resumed_from"] = resumed_from
        metadata["resume_start_epoch"] = start_epoch

    with open(out_dir / "meta.json", "w") as handle:
        json.dump(metadata, handle, indent=2)

    if not args.eval_only:
        train_model(
            model=model,
            train_loader=split_bundle.train_loader,
            valid_loader=split_bundle.valid_loader,
            device=device,
            n_epochs=args.n_epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            out_dir=out_dir,
            config=config.to_dict(),
            train_args=train_args,
            x1_weight=args.x1_weight,
            delta_weight=args.delta_weight,
            delta_corr_weight=args.delta_corr_weight,
            corr_reliability_threshold=args.corr_reliability_threshold,
            corr_reliability_floor=args.corr_reliability_floor,
            model_select_metric=args.model_select_metric,
            min_epochs=args.min_epochs,
            early_stop_patience=args.early_stop_patience,
            early_stop_min_delta=args.early_stop_min_delta,
            start_epoch=start_epoch,
            optimizer_state=optimizer_state,
            scheduler_state=scheduler_state,
            fast_valid=bool(args.fast_valid),
        )
        best_checkpoint_path = out_dir / "best_model.pt"
        if best_checkpoint_path.exists():
            payload = torch.load(best_checkpoint_path, map_location="cpu")
            (model.module if hasattr(model, "module") else model).load_state_dict(payload["model_state"])

    export_sample_metrics = bool(args.export_eval_details or args.export_sample_metrics)
    export_gene_metrics = bool(args.export_eval_details or args.export_gene_metrics)
    test_metrics = evaluate(
        model,
        split_bundle.test_loader,
        device,
        export_details_dir=out_dir if (export_sample_metrics or export_gene_metrics) else None,
        export_sample_metrics=export_sample_metrics,
        export_gene_metrics=export_gene_metrics,
        include_distribution_metrics=not bool(args.skip_distribution_metrics),
    )
    with open(out_dir / "test_metrics.json", "w") as handle:
        json.dump(test_metrics, handle, indent=2)
    print(json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()
