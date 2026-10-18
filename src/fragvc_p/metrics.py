from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import stats


def pearson_per_sample(pred: np.ndarray, true: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    pred = pred.astype(np.float32)
    true = true.astype(np.float32)

    pred_c = pred - pred.mean(axis=1, keepdims=True)
    true_c = true - true.mean(axis=1, keepdims=True)

    num = (pred_c * true_c).sum(axis=1)
    den = np.sqrt((pred_c**2).sum(axis=1) * (true_c**2).sum(axis=1)) + eps
    return num / den


def rmse_per_sample(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    pred = pred.astype(np.float32)
    true = true.astype(np.float32)
    return np.sqrt(np.mean((pred - true) ** 2, axis=1))


def rmse_global(pred: np.ndarray, true: np.ndarray) -> float:
    pred = pred.astype(np.float32)
    true = true.astype(np.float32)
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def mae_per_sample(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    pred = pred.astype(np.float32)
    true = true.astype(np.float32)
    return np.mean(np.abs(pred - true), axis=1)


def mae_global(pred: np.ndarray, true: np.ndarray) -> float:
    pred = pred.astype(np.float32)
    true = true.astype(np.float32)
    return float(np.mean(np.abs(pred - true)))


def spearman_per_sample(pred: np.ndarray, true: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    scores = []
    for pred_row, true_row in zip(pred.astype(np.float32), true.astype(np.float32)):
        score = stats.spearmanr(true_row, pred_row)[0]
        scores.append(0.0 if np.isnan(score) else score)
    return np.asarray(scores, dtype=np.float32)


def wasserstein_per_sample(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    pred = pred.astype(np.float32)
    true = true.astype(np.float32)
    return np.asarray(
        [stats.wasserstein_distance(true[i], pred[i]) for i in range(pred.shape[0])],
        dtype=np.float32,
    )


def wasserstein_per_gene_mean(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(wasserstein_per_gene(pred, true)))


def wasserstein_per_gene(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    pred = pred.astype(np.float32)
    true = true.astype(np.float32)
    n_workers = _metric_workers()
    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            values = list(
                pool.map(
                    lambda gene_idx: stats.wasserstein_distance(true[:, gene_idx], pred[:, gene_idx]),
                    range(pred.shape[1]),
                )
            )
    else:
        values = [
            stats.wasserstein_distance(true[:, gene_idx], pred[:, gene_idx])
            for gene_idx in range(pred.shape[1])
        ]
    return np.asarray(values, dtype=np.float32)


def _metric_workers() -> int:
    value = os.environ.get("FRAGVCP_METRIC_WORKERS")
    if value:
        return max(1, int(value))
    return min(16, os.cpu_count() or 1)


def _rbf_pairwise_mean(x: np.ndarray, y: np.ndarray, gamma: float, block_size: int = 512) -> float:
    total = 0.0
    count = 0
    x = x.astype(np.float32, copy=False)
    y = y.astype(np.float32, copy=False)
    for start in range(0, x.shape[0], block_size):
        xb = x[start : start + block_size]
        dist = (xb[:, None] - y[None, :]) ** 2
        total += float(np.exp(-gamma * dist).sum(dtype=np.float64))
        count += int(dist.size)
    return total / float(count)


def _mmd_gene_value(args: tuple[np.ndarray, np.ndarray, float]) -> float:
    pred_gene, true_gene, gamma = args
    k_xx = _rbf_pairwise_mean(pred_gene, pred_gene, gamma)
    k_yy = _rbf_pairwise_mean(true_gene, true_gene, gamma)
    k_xy = _rbf_pairwise_mean(pred_gene, true_gene, gamma)
    return float(k_xx + k_yy - 2.0 * k_xy)


def mmd_rbf_per_gene_mean(pred: np.ndarray, true: np.ndarray, gamma: float = 1.0) -> float:
    return float(np.mean(mmd_rbf_per_gene(pred, true, gamma=gamma)))


def mmd_rbf_per_gene(pred: np.ndarray, true: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    pred = pred.astype(np.float32)
    true = true.astype(np.float32)
    tasks = [(pred[:, gene_idx], true[:, gene_idx], gamma) for gene_idx in range(pred.shape[1])]
    n_workers = _metric_workers()
    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            values = list(pool.map(_mmd_gene_value, tasks))
    else:
        values = [_mmd_gene_value(task) for task in tasks]
    return np.asarray(values, dtype=np.float32)


def precision_at_k_per_sample(
    pred: np.ndarray,
    true: np.ndarray,
    k: int = 20,
    num_ref: int = 100,
) -> np.ndarray:
    """Asymmetric precision@k.

    For each sample:
        Pos P@k = |pred top-k positive genes intersect true top-num_ref positive genes| / k
        Neg P@k = |pred top-k negative genes intersect true top-num_ref negative genes| / k

    The default reference set contains 100 genes, with k such as 10/20/50.
    """
    n_samples, n_genes = pred.shape
    k = min(k, n_genes)
    num_ref = min(num_ref, n_genes)

    neg = np.zeros((n_samples,), dtype=np.float32)
    pos = np.zeros((n_samples,), dtype=np.float32)

    for i in range(n_samples):
        pred_row = pred[i]
        true_row = true[i]

        true_order = np.argsort(true_row)
        true_neg_ref = set(true_order[:num_ref].tolist())
        true_pos_ref = set(true_order[-num_ref:].tolist())

        pred_pos_k = set(np.argpartition(pred_row, -k)[-k:].tolist())
        pred_neg_k = set(np.argpartition(pred_row, k)[:k].tolist())

        pos[i] = len(pred_pos_k & true_pos_ref) / float(k)
        neg[i] = len(pred_neg_k & true_neg_ref) / float(k)

    return np.stack([neg, pos], axis=1)
