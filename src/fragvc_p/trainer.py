from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from .metrics import (
    mae_global,
    mae_per_sample,
    mmd_rbf_per_gene,
    mmd_rbf_per_gene_mean,
    pearson_per_sample,
    precision_at_k_per_sample,
    rmse_global,
    rmse_per_sample,
    spearman_per_sample,
    wasserstein_per_gene,
    wasserstein_per_gene_mean,
)


def delta_corr_loss(
    delta_pred: torch.Tensor,
    delta_true: torch.Tensor,
    reliability_threshold: float = 0.0,
    reliability_floor: float = 0.25,
    eps: float = 1e-8,
) -> torch.Tensor:
    pred_c = delta_pred - delta_pred.mean(dim=1, keepdim=True)
    true_c = delta_true - delta_true.mean(dim=1, keepdim=True)
    numerator = (pred_c * true_c).sum(dim=1)
    denominator = torch.sqrt((pred_c.square().sum(dim=1) * true_c.square().sum(dim=1)).clamp_min(eps))
    corr = numerator / (denominator + eps)
    per_sample_loss = 1.0 - corr
    if reliability_threshold <= 0.0:
        return per_sample_loss.mean()
    signal_rms = delta_true.square().mean(dim=1).sqrt()
    reliability = (signal_rms / reliability_threshold).clamp(min=reliability_floor, max=1.0)
    return (per_sample_loss * reliability).sum() / reliability.sum().clamp_min(eps)


def compute_loss(
    batch: dict,
    outputs: dict,
    x1_weight: float = 0.1,
    delta_weight: float = 1.0,
    delta_corr_weight: float = 0.8,
    corr_reliability_threshold: float = 0.0,
    corr_reliability_floor: float = 0.25,
) -> tuple[torch.Tensor, dict]:
    # L = delta_weight * MSE(delta) + delta_corr_weight * (1 - PCC(delta)) + x1_weight * MSE(x1_recon)
    x1 = batch["x1"]
    x2 = batch["x2"]
    delta_true = x2 - x1
    x1_recon = outputs["x1_recon"]
    delta_pred = outputs["delta_pred"]

    x1_loss = F.mse_loss(x1_recon, x1)
    delta_loss = F.mse_loss(delta_pred, delta_true)
    corr_loss = delta_corr_loss(
        delta_pred,
        delta_true,
        reliability_threshold=corr_reliability_threshold,
        reliability_floor=corr_reliability_floor,
    )
    total = x1_weight * x1_loss + delta_weight * delta_loss + delta_corr_weight * corr_loss
    result = {
        "loss": float(total.item()),
        "x1_loss": float(x1_loss.item()),
        "delta_loss": float(delta_loss.item()),
        "delta_corr_loss": float(corr_loss.item()),
    }
    return total, result


def _collect_predictions(model: nn.Module, loader, device: torch.device) -> tuple[dict, dict]:
    losses = defaultdict(float)
    count = 0
    x2_true_all = []
    x2_pred_all = []
    delta_true_all = []
    delta_pred_all = []
    metadata = defaultdict(list)

    model.eval()
    with torch.no_grad():
        for raw_batch in loader:
            batch = {
                "x1": raw_batch["x1"].to(device, non_blocking=True),
                "x2": raw_batch["x2"].to(device, non_blocking=True),
                "x1_binned": raw_batch["x1_binned"].to(device, non_blocking=True),
                "drug_feature": raw_batch["drug_feature"].to(device, non_blocking=True),
                "drug_fragment_features": raw_batch["drug_fragment_features"].to(device, non_blocking=True),
                "drug_node_feats": raw_batch["drug_node_feats"].to(device, non_blocking=True),
                "drug_node_mask": raw_batch["drug_node_mask"].to(device, non_blocking=True),
                "drug_target_mask": raw_batch["drug_target_mask"].to(device, non_blocking=True),
                "cell_label": raw_batch["cell_label"].to(device, non_blocking=True),
            }
            outputs = model(
                batch["x1"],
                batch["drug_feature"],
                x1_binned=batch["x1_binned"],
                drug_fragment_features=batch["drug_fragment_features"],
                drug_node_feats=batch["drug_node_feats"],
                drug_node_mask=batch["drug_node_mask"],
                drug_target_mask=batch["drug_target_mask"],
            )
            loss, loss_dict = compute_loss(batch=batch, outputs=outputs)
            batch_size = batch["x1"].shape[0]
            count += batch_size
            for key, value in loss_dict.items():
                losses[key] += value * batch_size

            x2_true = batch["x2"].detach().cpu().numpy()
            x2_pred = outputs["x2_pred"].detach().cpu().numpy()
            delta_true = (batch["x2"] - batch["x1"]).detach().cpu().numpy()
            delta_pred = outputs["delta_pred"].detach().cpu().numpy()
            x2_true_all.append(x2_true)
            x2_pred_all.append(x2_pred)
            delta_true_all.append(delta_true)
            delta_pred_all.append(delta_pred)
            for key in ["mol_id", "cid", "sig", "smiles"]:
                metadata[key].extend([str(value) for value in raw_batch[key]])

    if count == 0:
        raise RuntimeError("Empty loader encountered during evaluation")

    mean_losses = {key: value / count for key, value in losses.items()}
    arrays = {
        "x2_true": np.concatenate(x2_true_all, axis=0),
        "x2_pred": np.concatenate(x2_pred_all, axis=0),
        "delta_true": np.concatenate(delta_true_all, axis=0),
        "delta_pred": np.concatenate(delta_pred_all, axis=0),
        "metadata": dict(metadata),
    }
    return mean_losses, arrays


def _metric_block(
    pred: np.ndarray,
    true: np.ndarray,
    prefix: str,
    include_distribution: bool = True,
    fast: bool = False,
) -> dict:
    if fast:
        # Per-epoch validation only needs the model-selection metric; the scipy spearman/r2
        # loops are most of an epoch's wall clock otherwise. Training is unaffected.
        p20 = precision_at_k_per_sample(pred, true, k=20, num_ref=100)
        return {
            f"{prefix}_pearson": float(np.mean(pearson_per_sample(pred, true))),
            f"{prefix}_p20_mean": float(0.5 * (np.mean(p20[:, 0]) + np.mean(p20[:, 1]))),
        }
    p10 = precision_at_k_per_sample(pred, true, k=10, num_ref=100)
    p20 = precision_at_k_per_sample(pred, true, k=20, num_ref=100)
    p50 = precision_at_k_per_sample(pred, true, k=50, num_ref=100)
    metrics = {
        f"{prefix}_pearson": float(np.mean(pearson_per_sample(pred, true))),
        f"{prefix}_spearman": float(np.mean(spearman_per_sample(pred, true))),
        f"{prefix}_rmse": rmse_global(pred, true),
        f"{prefix}_mae": mae_global(pred, true),
        f"{prefix}_r2": float(
            np.mean(
                [
                    1.0 - (np.square(true[i] - pred[i]).sum() / (np.square(true[i] - true[i].mean()).sum() + 1e-8))
                    for i in range(true.shape[0])
                ]
            )
        ),
        f"{prefix}_neg_p@10": float(np.mean(p10[:, 0])),
        f"{prefix}_pos_p@10": float(np.mean(p10[:, 1])),
        f"{prefix}_neg_p@20": float(np.mean(p20[:, 0])),
        f"{prefix}_pos_p@20": float(np.mean(p20[:, 1])),
        f"{prefix}_p20_mean": float(0.5 * (np.mean(p20[:, 0]) + np.mean(p20[:, 1]))),
        f"{prefix}_neg_p@50": float(np.mean(p50[:, 0])),
        f"{prefix}_pos_p@50": float(np.mean(p50[:, 1])),
    }
    if include_distribution:
        metrics[f"{prefix}_wasserstein"] = wasserstein_per_gene_mean(pred, true)
        metrics[f"{prefix}_mmd"] = mmd_rbf_per_gene_mean(pred, true)
    return metrics


def _sample_metric_block(pred: np.ndarray, true: np.ndarray, prefix: str) -> dict[str, np.ndarray]:
    p20 = precision_at_k_per_sample(pred, true, k=20, num_ref=100)
    return {
        f"{prefix}_pearson": pearson_per_sample(pred, true),
        f"{prefix}_spearman": spearman_per_sample(pred, true),
        f"{prefix}_neg_p@20": p20[:, 0],
        f"{prefix}_pos_p@20": p20[:, 1],
        f"{prefix}_rmse": rmse_per_sample(pred, true),
        f"{prefix}_mae": mae_per_sample(pred, true),
    }


def _write_sample_metrics(arrays: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = arrays["metadata"]
    n_samples = arrays["delta_true"].shape[0]
    sample_data = {
        "sample_index": np.arange(n_samples, dtype=np.int64),
        "sig": metadata.get("sig", [""] * n_samples),
        "cid": metadata.get("cid", [""] * n_samples),
        "mol_id": metadata.get("mol_id", [""] * n_samples),
        "smiles": metadata.get("smiles", [""] * n_samples),
    }
    sample_data.update(_sample_metric_block(arrays["x2_pred"], arrays["x2_true"], prefix="reference"))
    sample_data.update(_sample_metric_block(arrays["delta_pred"], arrays["delta_true"], prefix="xdeg"))
    pd.DataFrame(sample_data).to_csv(out_dir / "test_sample_metrics.csv", index=False)


def _write_gene_distribution_metrics(arrays: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_genes = arrays["delta_true"].shape[1]
    pd.DataFrame(
        {
            "gene_index": np.arange(n_genes, dtype=np.int64),
            "xdeg_wasserstein": wasserstein_per_gene(arrays["delta_pred"], arrays["delta_true"]),
            "xdeg_mmd": mmd_rbf_per_gene(arrays["delta_pred"], arrays["delta_true"]),
        }
    ).to_csv(out_dir / "test_gene_distribution_metrics.csv", index=False)


def evaluate(
    model: nn.Module,
    loader,
    device: torch.device,
    export_details_dir: Path | None = None,
    export_sample_metrics: bool = False,
    export_gene_metrics: bool = False,
    include_distribution_metrics: bool = True,
    fast: bool = False,
) -> dict:
    loss_dict, arrays = _collect_predictions(model, loader, device)
    metrics = {}
    metrics.update(loss_dict)
    metrics.update(
        _metric_block(arrays["x2_pred"], arrays["x2_true"], prefix="reference", include_distribution=False, fast=fast)
    )
    metrics.update(
        _metric_block(
            arrays["delta_pred"],
            arrays["delta_true"],
            prefix="xdeg",
            include_distribution=include_distribution_metrics,
            fast=fast,
        )
    )
    if export_details_dir is not None:
        if export_sample_metrics:
            _write_sample_metrics(arrays, export_details_dir)
        if export_gene_metrics:
            _write_gene_distribution_metrics(arrays, export_details_dir)
    return metrics


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    out_dir: Path,
    filename: str,
    config: dict,
    train_args: dict,
    epoch: int,
    metrics: dict,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
) -> None:
    core = model.module if hasattr(model, "module") else model  # unwrap DataParallel
    payload = {
        "model_state": core.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "config": config,
        "train_args": train_args,
        "epoch": int(epoch),
        "metrics": metrics,
    }
    torch.save(payload, out_dir / filename)


def train_model(
    model: nn.Module,
    train_loader,
    valid_loader,
    device: torch.device,
    n_epochs: int,
    learning_rate: float,
    weight_decay: float,
    out_dir: Path,
    config: dict,
    train_args: dict,
    x1_weight: float = 0.1,
    delta_weight: float = 1.0,
    delta_corr_weight: float = 0.8,
    corr_reliability_threshold: float = 0.0,
    corr_reliability_floor: float = 0.25,
    model_select_metric: str = "valid_xdeg_pearson",
    min_epochs: int = 12,
    early_stop_patience: int | None = None,
    early_stop_min_delta: float = 1e-4,
    warmup_frac: float = 0.05,
    min_lr_ratio: float = 0.01,
    start_epoch: int = 0,
    optimizer_state: dict | None = None,
    scheduler_state: dict | None = None,
    fast_valid: bool = False,
) -> tuple[pd.DataFrame, dict]:
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate, weight_decay=weight_decay)

    # Warmup -> cosine LR, stepped per batch.
    steps_per_epoch = max(1, len(train_loader))
    total_steps = max(1, n_epochs * steps_per_epoch)
    warmup_steps = max(1, int(round(warmup_frac * total_steps)))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, progress)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    # Build scheduler before restoring state so LambdaLR captures the base LR.
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    if optimizer_state:
        optimizer.load_state_dict(optimizer_state)
    if scheduler_state:
        scheduler.load_state_dict(scheduler_state)

    history = []
    best_value = None
    best_epoch = -1
    history_path = out_dir / "train_log.csv"

    if start_epoch > 0 and history_path.exists():
        history_df = pd.read_csv(history_path)
        history = history_df.to_dict(orient="records")
        if history:
            metric_values = [
                (int(row["epoch"]), row.get(model_select_metric))
                for row in history
                if row.get(model_select_metric) is not None
            ]
            if metric_values:
                maximize_metric = (
                    model_select_metric.endswith("pearson")
                    or model_select_metric.endswith("p@10")
                    or model_select_metric.endswith("p@20")
                    or model_select_metric.endswith("p@100")
                    or model_select_metric.endswith("p20_mean")
                    or model_select_metric.endswith("r2")
                )
                best_epoch, best_value = (
                    max(metric_values, key=lambda item: item[1])
                    if maximize_metric
                    else min(metric_values, key=lambda item: item[1])
                )

    for epoch in range(start_epoch, n_epochs):
        model.train()
        running = defaultdict(float)
        seen = 0
        for batch in train_loader:
            batch = {
                "x1": batch["x1"].to(device, non_blocking=True),
                "x2": batch["x2"].to(device, non_blocking=True),
                "x1_binned": batch["x1_binned"].to(device, non_blocking=True),
                "drug_feature": batch["drug_feature"].to(device, non_blocking=True),
                "drug_fragment_features": batch["drug_fragment_features"].to(device, non_blocking=True),
                "drug_node_feats": batch["drug_node_feats"].to(device, non_blocking=True),
                "drug_node_mask": batch["drug_node_mask"].to(device, non_blocking=True),
                "drug_target_mask": batch["drug_target_mask"].to(device, non_blocking=True),
            }
            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                batch["x1"],
                batch["drug_feature"],
                x1_binned=batch["x1_binned"],
                drug_fragment_features=batch["drug_fragment_features"],
                drug_node_feats=batch["drug_node_feats"],
                drug_node_mask=batch["drug_node_mask"],
                drug_target_mask=batch["drug_target_mask"],
            )
            loss, loss_dict = compute_loss(
                batch=batch,
                outputs=outputs,
                x1_weight=x1_weight,
                delta_weight=delta_weight,
                delta_corr_weight=delta_corr_weight,
                corr_reliability_threshold=corr_reliability_threshold,
                corr_reliability_floor=corr_reliability_floor,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            batch_size = batch["x1"].shape[0]
            seen += batch_size
            for key, value in loss_dict.items():
                running[key] += value * batch_size

        train_epoch = {f"train_{key}": value / seen for key, value in running.items()}
        # Skip distribution metrics during per-epoch validation (computed on test only).
        valid_epoch = {
            f"valid_{key}": value
            for key, value in evaluate(
                model, valid_loader, device, include_distribution_metrics=False, fast=fast_valid
            ).items()
        }
        row = {"epoch": int(epoch), "lr": float(optimizer.param_groups[0]["lr"]), **train_epoch, **valid_epoch}
        history.append(row)

        current_value = row.get(model_select_metric)
        improved = False
        if current_value is not None:
            if best_value is None:
                improved = True
            elif (
                model_select_metric.endswith("pearson")
                or model_select_metric.endswith("p@10")
                or model_select_metric.endswith("p@20")
                or model_select_metric.endswith("p@100")
                or model_select_metric.endswith("p20_mean")
                or model_select_metric.endswith("r2")
            ):
                improved = current_value > (best_value + early_stop_min_delta)
            else:
                improved = current_value < (best_value - early_stop_min_delta)

        if improved:
            best_value = current_value
            best_epoch = epoch
            save_checkpoint(model, optimizer, out_dir, "best_model.pt", config, train_args, epoch, valid_epoch, scheduler=scheduler)

        save_checkpoint(model, optimizer, out_dir, "last_model.pt", config, train_args, epoch, valid_epoch, scheduler=scheduler)

        print(
            f"[Epoch {epoch:03d}] "
            f"lr={row['lr']:.2e} "
            f"train_loss={row['train_loss']:.4f} "
            f"valid_loss={row['valid_loss']:.4f} "
            f"valid_reference_pcc={row['valid_reference_pearson']:.4f} "
            f"valid_xdeg_pcc={row['valid_xdeg_pearson']:.4f} "
            f"valid_xdeg_p20={row['valid_xdeg_p20_mean']:.4f}",
            flush=True,
        )

    history_df = pd.DataFrame(history)
    summary = {
        "best_epoch": int(best_epoch),
        "best_metric_name": model_select_metric,
        "best_metric_value": float(best_value) if best_value is not None else None,
        "epochs_requested": int(n_epochs),
        "epochs_completed": int(len(history_df)),
        "lr_schedule": "warmup_cosine",
        "base_lr": float(learning_rate),
        "min_lr": float(learning_rate * min_lr_ratio),
        "warmup_steps": int(warmup_steps),
        "total_steps": int(total_steps),
        "early_stopping": False,
    }
    with open(out_dir / "train_summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    history_df.to_csv(out_dir / "train_log.csv", index=False)
    return history_df, summary
