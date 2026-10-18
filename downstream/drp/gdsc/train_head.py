"""Fine-tune a drug-response head on the cached FragVC-P features (CSG2A Table 1 protocol).

Ten-fold cross-validation under the four partitioning schemes of Partin et al. (2023) as
used by Bang et al. (2024):

  mixed       random over (cell line, drug) pairs
  cell_blind  every fold holds out a disjoint set of cell lines
  drug_blind  every fold holds out a disjoint set of drugs
  disjoint    test pairs use both a held-out cell line and a held-out drug, and the
              training set sees neither

The head mirrors CSG2A's: three projection towers (basal profile / predicted perturbed
profile / chemical representation) concatenated into a 3-layer MLP, MSE loss, Adam with
cosine decay and early stopping on validation loss. Every cached tensor is small enough
to sit on the GPU, so a fold is a few minutes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT, ROOT / "src"):
    value = str(path)
    if value not in sys.path:
        sys.path.insert(0, value)

SCHEMES = ("mixed", "cell_blind", "drug_blind", "disjoint")


# --------------------------------------------------------------------------- splits
def assign_folds(n_items: int, n_folds: int, rng: np.random.Generator) -> np.ndarray:
    order = rng.permutation(n_items)
    folds = np.empty(n_items, dtype=np.int64)
    folds[order] = np.arange(n_items) % n_folds
    return folds


def make_split(ci: np.ndarray, di: np.ndarray, scheme: str, fold: int, n_folds: int, seed: int):
    """Return boolean (train, valid, test) masks for one CV fold."""
    rng = np.random.default_rng(seed)
    row_f = assign_folds(len(ci), n_folds, rng)
    cell_f = assign_folds(int(ci.max()) + 1, n_folds, rng)[ci]
    drug_f = assign_folds(int(di.max()) + 1, n_folds, rng)[di]
    vfold = (fold + 1) % n_folds

    if scheme == "mixed":
        test, valid = row_f == fold, row_f == vfold
    elif scheme == "cell_blind":
        test, valid = cell_f == fold, cell_f == vfold
    elif scheme == "drug_blind":
        test, valid = drug_f == fold, drug_f == vfold
    elif scheme == "disjoint":
        test = (cell_f == fold) & (drug_f == fold)
        valid = (cell_f == vfold) & (drug_f == vfold)
        train = (~np.isin(cell_f, [fold, vfold])) & (~np.isin(drug_f, [fold, vfold]))
        return train, valid, test
    else:
        raise ValueError(scheme)
    return ~(test | valid), valid, test


# --------------------------------------------------------------------------- model
class Tower(nn.Module):
    def __init__(self, in_dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class ResponseHead(nn.Module):
    def __init__(self, dims: dict[str, int], hidden1: int = 512, hidden2: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.keys = list(dims)
        self.towers = nn.ModuleDict({k: Tower(d, hidden1, dropout) for k, d in dims.items()})
        self.mlp = nn.Sequential(
            nn.Linear(hidden1 * len(dims), hidden1), nn.BatchNorm1d(hidden1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2), nn.BatchNorm1d(hidden2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden2, 1),
        )

    def forward(self, feats: dict[str, torch.Tensor]):
        return self.mlp(torch.cat([self.towers[k](feats[k]) for k in self.keys], dim=-1)).squeeze(-1)


# --------------------------------------------------------------------------- data
class Cache:
    """All cached backbone outputs, resident on the GPU."""

    def __init__(self, feat_dir: Path, device, groups: list[str]) -> None:
        self.device = device
        self.groups = groups
        idx = pd.read_csv(feat_dir / "pairs_index.csv").reset_index(drop=True)
        self.index = idx
        self.ci = idx.cell_idx.to_numpy()
        self.di = idx.drug_idx.to_numpy()
        self.y = torch.tensor(idx.ln_ic50.to_numpy(), dtype=torch.float32, device=device)
        self.ci_t = torch.tensor(self.ci, device=device)
        self.di_t = torch.tensor(self.di, device=device)
        self.basal = torch.tensor(np.load(feat_dir / "cell_basal.npy"), device=device)
        self.x1 = torch.tensor(np.load(feat_dir / "cell_x1.npy"), device=device)
        self.drug_vec = torch.tensor(np.load(feat_dir / "drug_vec.npy"), device=device)
        self.delta = torch.tensor(np.load(feat_dir / "delta.npy"), device=device)
        self.pert_cls = torch.tensor(np.load(feat_dir / "pert_cls.npy"), device=device).float()
        self._norm: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def fit_norm(self, train_rows: torch.Tensor) -> None:
        """Standardise the two learned vector features using training rows only.

        The gene profiles are already on a fixed scale, but the drug and CLS vectors are
        raw transformer activations. Fitting their moments on the training split keeps
        the blind splits honest -- no test-set drug or cell line touches the statistics.
        """
        d = self.di_t[train_rows].unique()
        self._norm["drug"] = (self.drug_vec[d].mean(0), self.drug_vec[d].std(0).clamp(min=1e-6))
        self._norm["pert_cls"] = (self.pert_cls[train_rows].mean(0),
                                  self.pert_cls[train_rows].std(0).clamp(min=1e-6))

    @property
    def dims(self) -> dict[str, int]:
        d = {"basal": self.basal.shape[1], "pred_gex": self.x1.shape[1],
             "drug": self.drug_vec.shape[1], "pert_cls": self.pert_cls.shape[1],
             "delta": self.delta.shape[1]}
        return {k: d[k] for k in self.groups}

    def batch(self, rows: torch.Tensor) -> dict[str, torch.Tensor]:
        c, d = self.ci_t[rows], self.di_t[rows]
        out = {}
        if "basal" in self.groups:
            out["basal"] = self.basal[c]
        if "pred_gex" in self.groups:
            out["pred_gex"] = self.x1[c] + self.delta[rows].float()
        if "delta" in self.groups:
            out["delta"] = self.delta[rows].float()
        if "drug" in self.groups:
            mu, sd = self._norm["drug"]
            out["drug"] = (self.drug_vec[d] - mu) / sd
        if "pert_cls" in self.groups:
            mu, sd = self._norm["pert_cls"]
            out["pert_cls"] = (self.pert_cls[rows] - mu) / sd
        return out


# --------------------------------------------------------------------------- train
def evaluate(model, cache, rows, batch):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            preds.append(model(cache.batch(rows[i : i + batch])))
    pred = torch.cat(preds)
    true = cache.y[rows]
    rmse = torch.sqrt(torch.mean((pred - true) ** 2)).item()
    pc, tc = pred - pred.mean(), true - true.mean()
    pcc = (pc @ tc / (pc.norm() * tc.norm()).clamp(min=1e-12)).item()
    return rmse, pcc, pred


def run_fold(cache, scheme, fold, args, device):
    tr, va, te = make_split(cache.ci, cache.di, scheme, fold, args.n_folds, args.split_seed)
    rows = {k: torch.tensor(np.where(m)[0], device=device) for k, m in (("train", tr), ("valid", va), ("test", te))}
    if min(len(v) for v in rows.values()) < 32:
        return None
    cache.fit_norm(rows["train"])

    torch.manual_seed(args.seed + fold)
    model = ResponseHead(cache.dims, args.hidden1, args.hidden2, args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr_init, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.patience, eta_min=args.lr_final)
    crit = nn.MSELoss()

    best, best_state, bad = float("inf"), None, 0
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        perm = rows["train"][torch.randperm(len(rows["train"]), device=device)]
        for i in range(0, len(perm), args.batch):
            b = perm[i : i + args.batch]
            if len(b) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            crit(model(cache.batch(b)), cache.y[b]).backward()
            opt.step()
        if epoch <= args.patience:
            sched.step()
        vrmse, vpcc, _ = evaluate(model, cache, rows["valid"], args.eval_batch)
        if vrmse < best - 1e-5:
            best, bad = vrmse, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    trmse, tpcc, test_pred = evaluate(model, cache, rows["test"], args.eval_batch)
    if args.save_artifacts:
        artifact_dir = Path(args.out_dir) / "artifacts"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        test_rows = rows["test"].detach().cpu().numpy()
        pred_frame = pd.DataFrame({
            "row_id": test_rows,
            "cell_idx": cache.ci[test_rows],
            "drug_idx": cache.di[test_rows],
            "observed_ln_ic50": cache.y[rows["test"]].detach().cpu().numpy(),
            "predicted_ln_ic50": test_pred.detach().cpu().numpy(),
            "scheme": scheme,
            "fold": fold,
        })
        pred_frame.to_csv(artifact_dir / f"predictions_{scheme}_fold{fold}.csv", index=False)
        torch.save({
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "scheme": scheme,
            "fold": fold,
            "groups": cache.groups,
            "dims": cache.dims,
            "normalization": {
                k: (mu.detach().cpu(), sd.detach().cpu())
                for k, (mu, sd) in cache._norm.items()
            },
            "args": vars(args),
        }, artifact_dir / f"head_{scheme}_fold{fold}.pt")
    # The published RMSEs are on a slightly different GDSC subset, so also report RMSE
    # relative to the spread of the fold's own targets, which is scale-free.
    y_std = cache.y[rows["test"]].std().item()
    return {"scheme": scheme, "fold": fold, "epochs": epoch, "valid_rmse": best,
            "test_rmse": trmse, "test_pcc": tpcc,
            "test_y_std": y_std, "test_nrmse": trmse / max(y_std, 1e-9),
            "n_train": int(tr.sum()), "n_valid": int(va.sum()), "n_test": int(te.sum())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--feat_dir", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--schemes", type=str, default=",".join(SCHEMES))
    p.add_argument("--folds", type=str, default="all")
    p.add_argument("--groups", type=str, default="basal,pred_gex,drug")
    p.add_argument("--n_folds", type=int, default=10)
    p.add_argument("--split_seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--eval_batch", type=int, default=4096)
    p.add_argument("--lr_init", type=float, default=1e-4)
    p.add_argument("--lr_final", type=float, default=1e-5)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--hidden1", type=int, default=512)
    p.add_argument("--hidden2", type=int, default=64)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--max_epochs", type=int, default=300)
    p.add_argument("--tag", type=str, default="run")
    p.add_argument("--save_artifacts", action="store_true",
                   help="save the best head checkpoint and per-sample test predictions")
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    cache = Cache(Path(args.feat_dir), device, groups)
    folds = range(args.n_folds) if args.folds == "all" else [int(f) for f in args.folds.split(",")]

    results = []
    for scheme in [s.strip() for s in args.schemes.split(",") if s.strip()]:
        for fold in folds:
            t0 = time.time()
            r = run_fold(cache, scheme, fold, args, device)
            if r is None:
                print(f"[{scheme} f{fold}] skipped (empty split)", flush=True)
                continue
            r["seconds"] = round(time.time() - t0, 1)
            results.append(r)
            print(f"[{scheme} f{fold}] RMSE {r['test_rmse']:.4f}  PCC {r['test_pcc']:.4f}  "
                  f"(ep {r['epochs']}, n_test {r['n_test']}, {r['seconds']}s)", flush=True)
            pd.DataFrame(results).to_csv(out_dir / f"folds_{args.tag}.csv", index=False)

    df = pd.DataFrame(results)
    summary = (df.groupby("scheme")
                 .agg(rmse_mean=("test_rmse", "mean"), rmse_std=("test_rmse", "std"),
                      pcc_mean=("test_pcc", "mean"), pcc_std=("test_pcc", "std"), n=("fold", "count"))
                 .reset_index())
    summary.to_csv(out_dir / f"summary_{args.tag}.csv", index=False)
    json.dump(vars(args), open(out_dir / f"args_{args.tag}.json", "w"), indent=2)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
