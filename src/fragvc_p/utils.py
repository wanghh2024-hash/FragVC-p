from __future__ import annotations

import random
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.model_selection import GroupKFold


def setup_seed(random_seed: int) -> None:
    np.random.seed(random_seed)
    random.seed(random_seed)
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(random_seed)
        torch.cuda.manual_seed_all(random_seed)
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _to_str_simple(x):
    if isinstance(x, (bytes, bytearray, np.bytes_)):
        return x.decode("utf-8")
    return str(x)


def _decode_bytes_array(arr: np.ndarray) -> np.ndarray:
    if arr.dtype.kind == "S":
        return np.array([_to_str_simple(x) for x in arr], dtype=object)
    if arr.dtype.kind == "O":
        sample = arr[: min(10, arr.shape[0])]
        if any(isinstance(x, (bytes, bytearray, np.bytes_)) for x in sample):
            return np.array([_to_str_simple(x) for x in arr], dtype=object)
    return arr


def load_from_hdf(fname: str | Path) -> dict:
    data = {}
    with h5py.File(fname, "r") as handle:
        for key in handle:
            data[key] = np.asarray(handle[key])
            if data[key].size == 0:
                continue
            data[key] = _decode_bytes_array(data[key])
    return data


def save_to_hdf(fname: str | Path, data: dict) -> None:
    with h5py.File(fname, "w") as handle:
        for key, item in data.items():
            arr = np.asarray(item)
            if arr.size == 0:
                handle[key] = arr
                continue
            if arr.dtype.kind in ("U", "O"):
                arr = np.array([_to_str_simple(x) for x in arr], dtype=np.bytes_)
            handle[key] = arr


def subset_dict(data: dict, indices) -> dict:
    result = {}
    idx = np.asarray(indices)
    for key, value in data.items():
        if isinstance(value, np.ndarray):
            result[key] = value[idx]
    return result


def _normalize_group_labels(groups) -> np.ndarray:
    arr = np.asarray(groups)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    out = []
    for value in arr:
        if isinstance(value, (list, tuple, np.ndarray)) and len(value) == 1:
            value = value[0]
        if isinstance(value, (bytes, bytearray, np.bytes_)):
            value = value.decode("utf-8")
        out.append(str(value))
    return np.array(out, dtype=object)


def _ensure_lincs_index(data: dict) -> dict:
    if "LINCS_index" in data:
        return data
    for key in ["canonical_smiles", "cid", "sig"]:
        if key in data:
            data["LINCS_index"] = np.arange(len(data[key]))
            return data
    first_key = next(iter(data.keys()))
    data["LINCS_index"] = np.arange(len(data[first_key]))
    return data


def get_splits_by_group_kfold(groups, n_splits: int, shuffle: bool, random_state: int | None, final: bool = False):
    if n_splits < 3:
        raise ValueError("n_splits must be at least 3")
    kfold = GroupKFold(n_splits=n_splits)
    groups = _normalize_group_labels(groups)

    if shuffle:
        unique_groups = np.unique(groups)
        renamed = sklearn.utils.shuffle(np.arange(len(unique_groups)), random_state=random_state)
        group_to_idx = {group: int(renamed[i]) for i, group in enumerate(unique_groups)}
        groups_renamed = np.array([group_to_idx[group] for group in groups], dtype=int)
        split_iter = kfold.split(X=np.zeros(groups.shape[0]), groups=groups_renamed)
    else:
        split_iter = kfold.split(X=np.zeros(groups.shape[0]), groups=groups)

    folds = [list(item[1]) for item in split_iter]
    fold_ids = list(range(len(folds)))
    if final:
        # Final/deployment model: train on all but one fold, last fold = valid (= test alias).
        train_idx = sum([folds[i] for i in fold_ids[:-1]], [])
        valid_idx = test_idx = folds[fold_ids[-1]]
    else:
        train_idx = sum([folds[i] for i in fold_ids[:-2]], [])
        valid_idx = folds[fold_ids[-2]]
        test_idx = folds[fold_ids[-1]]
    return train_idx, valid_idx, test_idx


def split_data(data: dict, n_folds: int = 5, split_type: str = "random_split", rnds: int | None = None, final: bool = False):
    data = _ensure_lincs_index(data)
    group_key = "sig" if split_type == "random_split" else "canonical_smiles"
    if split_type not in {"random_split", "smiles_split"}:
        raise ValueError(f"Unsupported split_type: {split_type}")
    train_idx, valid_idx, test_idx = get_splits_by_group_kfold(
        data[group_key], n_folds, shuffle=True, random_state=rnds, final=final
    )
    return subset_dict(data, train_idx), subset_dict(data, valid_idx), subset_dict(data, test_idx)


def split_data_cells_cv(data: dict, fold_id: int, n_folds: int = 5, partition_seed: int = 0):
    """reference grouped cold-cell split: proper fivefold CV grouped by cell line.

    Cell lines are partitioned once into ``n_folds`` disjoint groups (GroupKFold
    over a deterministic label shuffle). For run ``fold_id`` that fold becomes the
    test set, the next fold is validation, and the rest are training -- so every
    cell line is tested exactly once across the five runs (train:valid:test = 3:1:1
    in folds). This follows the fivefold cross-validation grouping protocol used by the reference data
    cell line". Note: GroupKFold balances folds by group size, so reshuffling the
    random seed barely changes the partition for the few, size-imbalanced cell
    lines; rotating ``fold_id`` (not the seed) is what yields five distinct folds.
    """
    data = _ensure_lincs_index(data)
    groups = _normalize_group_labels(data["cid"])
    unique_groups = np.unique(groups)
    renamed = sklearn.utils.shuffle(np.arange(len(unique_groups)), random_state=partition_seed)
    group_to_idx = {group: int(renamed[i]) for i, group in enumerate(unique_groups)}
    groups_renamed = np.array([group_to_idx[group] for group in groups], dtype=int)
    folds = [np.asarray(item[1]) for item in GroupKFold(n_splits=n_folds).split(np.zeros(len(groups)), groups=groups_renamed)]
    k = int(fold_id) % n_folds
    test_idx = folds[k]
    valid_idx = folds[(k + 1) % n_folds]
    train_idx = np.concatenate([folds[i] for i in range(n_folds) if i not in (k, (k + 1) % n_folds)])
    return subset_dict(data, train_idx), subset_dict(data, valid_idx), subset_dict(data, test_idx)


def split_data_group_cv_grouped(data: dict, fold_id: int, group_key: str, n_folds: int = 5,
                              partition_seed: int = 0):
    """Grouped 5-fold CV by ``group_key``: 4:1 train:test, and no validation set.

    The shipped split columns (`split_N`, `split_cold_drug_N`, `split_cold_cell_N` in
    `l1000_sdst_78453.h5ad`) carry only `train`/`test` labels at 80/20 -- a textbook k-fold with
    no third partition -- and their loader does `if val_data.n_obs == 0: val_data = test_data`.
    We reproduce that exactly, so `valid` IS `test` here and model selection happens on the test
    set. Our standard `split_data` instead spends a whole fold on validation
    (train:valid:test = 3:1:1), training on only 60% of the rows, which is what made our numbers
    incomparable to the published ones.
    """
    data = _ensure_lincs_index(data)
    groups = _normalize_group_labels(data[group_key])
    unique_groups = np.unique(groups)
    renamed = sklearn.utils.shuffle(np.arange(len(unique_groups)), random_state=partition_seed)
    group_to_idx = {group: int(renamed[i]) for i, group in enumerate(unique_groups)}
    groups_renamed = np.array([group_to_idx[group] for group in groups], dtype=int)
    folds = [np.asarray(item[1]) for item in GroupKFold(n_splits=n_folds).split(np.zeros(len(groups)), groups=groups_renamed)]

    k = int(fold_id) % n_folds
    test_idx = folds[k]
    train_idx = np.concatenate([folds[i] for i in range(n_folds) if i != k])
    train, test = subset_dict(data, train_idx), subset_dict(data, test_idx)
    return train, test, test  # valid IS test for this protocol


def split_data_cells_cv_grouped(data: dict, fold_id: int, n_folds: int = 5, partition_seed: int = 0):
    """reference grouped cold-cell CV: 4:1 train:test over cell lines, no validation set.

    Same test folds as ``split_data_cells_cv`` (so test sets stay comparable), but the fold that
    that function spent on validation is now trained on: 131 cell lines instead of 100.
    See :func:`split_data_group_cv_grouped` for why `valid` IS `test`.
    """
    return split_data_group_cv_grouped(data, fold_id=fold_id, group_key="cid", n_folds=n_folds,
                                     partition_seed=partition_seed)


def split_data_cid(data: dict, train_cell_count: str = "all", seed: int = 1234):
    data = _ensure_lincs_index(data)
    cell_ls_pretrain = ["HT29", "NPC", "A375", "PC3", "ASC", "MCF7", "HCC515", "VCAP", "HA1E", "A549"]

    df_data = pd.DataFrame(data["cid"], columns=["cid"])
    df_data_cid = df_data.value_counts("cid").reset_index()
    df_data_cid.columns = ["cid", "count"]

    test_cell_ls = df_data_cid[~df_data_cid["cid"].isin(cell_ls_pretrain)].sample(
        n=7,
        replace=False,
        random_state=seed,
    )["cid"].tolist()
    valid_cell_ls = df_data_cid[~df_data_cid["cid"].isin(cell_ls_pretrain + test_cell_ls)].sample(
        n=7,
        replace=False,
        random_state=seed,
    )["cid"].tolist()

    if train_cell_count == "all":
        train_cell_ls = df_data_cid[~df_data_cid["cid"].isin(valid_cell_ls + test_cell_ls)]["cid"].tolist()
    else:
        train_cell_ls = df_data_cid[~df_data_cid["cid"].isin(valid_cell_ls + test_cell_ls)].sample(
            n=int(train_cell_count),
            replace=False,
            random_state=seed,
        )["cid"].tolist()

    train_idx = df_data[df_data["cid"].isin(train_cell_ls)].index.tolist()
    valid_idx = df_data[df_data["cid"].isin(valid_cell_ls)].index.tolist()
    test_idx = df_data[df_data["cid"].isin(test_cell_ls)].index.tolist()
    return subset_dict(data, train_idx), subset_dict(data, valid_idx), subset_dict(data, test_idx)
