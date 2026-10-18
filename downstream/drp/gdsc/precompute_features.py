"""Run the frozen FragVC-P backbone over every GDSC (cell line, drug) pair and cache its outputs.

The CSG2A paper's best configuration keeps the pretrained transcriptome model completely
frozen during GDSC fine-tuning, and for FragVC-P freezing is also the only coherent
choice: the cell tokens are produced by `digitize`-ing x1 into 128 equal-frequency bins,
which is not differentiable, so a trainable scaling layer in front of the backbone could
never receive gradient through the tokenizer path. We therefore align GDSC expression
into LINCS space with a fixed per-gene affine map and cache the backbone outputs once;
the trainable part is the prediction head (see train_head.py).

Caching also exploits the backbone's factorisation: `base_tokens` depend only on the cell
line, and `drug_state` at every fusion depth depends only on the drug (the drug
co-evolution blocks never attend to the cell). Only the cross/perturbation stack is
pair-specific, which is what makes 40 CV runs affordable. `--verify N` checks the fast
path against a plain `model.forward` on N random pairs.

Outputs (into --out_dir):
  cell_basal.npy   (n_cells, 978) f32   robust z-scored GDSC profile (head input, unaligned)
  cell_x1.npy      (n_cells, 978) f32   the same profile aligned into LINCS x1 space
  drug_vec.npy     (n_drugs, 768) f32   [first token | masked mean] of the final drug state
  delta.npy        (n_pairs, 978) f16   predicted perturbation  (x2_pred = cell_x1 + delta)
  pert_cls.npy     (n_pairs, 384) f16   CLS token of the perturbed cell representation
  pairs_index.csv  cell_idx, drug_idx, ln_ic50, model_id, smiles   (row order of delta.npy)
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT, ROOT / "src"):
    value = str(path)
    if value not in sys.path:
        sys.path.insert(0, value)

from fragvc_p import FragVCPConfig, FragVCPModel  # noqa: E402
from fragvc_p.data import compute_gene_bin_edges, digitize_expression  # noqa: E402
from fragvc_p.drug_tokens import smiles_to_fragment_ecfp_features  # noqa: E402


def align_expression(gdsc_z: np.ndarray, lincs_x1: np.ndarray, mode: str) -> np.ndarray:
    """Map GDSC robust z-scores onto the marginal distribution FragVC-P was trained on.

    FragVC-P's x1 is LINCS log2 expression (mean ~8.45, sd ~2.22), not a z-score, so the
    GDSC profile has to be put on that scale before binning or the tokens all collapse
    into the bottom bins.
    """
    if mode == "zmatch":
        mu = lincs_x1.mean(axis=0)
        sd = lincs_x1.std(axis=0)
        return (gdsc_z * sd[None, :] + mu[None, :]).astype(np.float32)
    if mode == "global":
        return (gdsc_z * lincs_x1.std() + lincs_x1.mean()).astype(np.float32)
    if mode == "quantile":
        # Per-gene rank -> LINCS empirical quantile of the same gene.
        n = gdsc_z.shape[0]
        out = np.empty_like(gdsc_z, dtype=np.float32)
        probs = (np.arange(n) + 0.5) / n
        for g in range(gdsc_z.shape[1]):
            order = np.argsort(gdsc_z[:, g], kind="stable")
            out[order, g] = np.quantile(lincs_x1[:, g], probs).astype(np.float32)
        return out
    raise ValueError(f"unknown align mode: {mode}")


@torch.no_grad()
def encode_cells(model: FragVCPModel, x1_binned: np.ndarray, device, batch: int) -> torch.Tensor:
    out = []
    for i in range(0, len(x1_binned), batch):
        b = torch.from_numpy(x1_binned[i : i + batch]).to(device)
        out.append(model.encode_cell(b).half().cpu())
    return torch.cat(out)


@torch.no_grad()
def encode_drugs(model: FragVCPModel, feats: dict, device, batch: int):
    """Return per-fusion-depth drug states (n_drugs, n_layers, n_tok, dim) + padding mask."""
    states, masks = [], []
    n = len(feats["drug_feature"])
    for i in range(0, n, batch):
        sl = slice(i, i + batch)
        df = torch.from_numpy(feats["drug_feature"][sl]).to(device)
        fr = torch.from_numpy(feats["fragment"][sl]).to(device)
        nf = torch.from_numpy(feats["node_feats"][sl]).float().to(device)
        nm = torch.from_numpy(feats["node_mask"][sl]).to(device)
        tokens, kpm = model.drug_encoder(df, fr, nf, nm)
        per_layer = []
        state = tokens
        for blk in model.drug_self_blocks:
            state = blk(state, key_padding_mask=kpm)
            per_layer.append(state)
        states.append(torch.stack(per_layer, dim=1).half().cpu())
        masks.append(kpm.cpu())
    return torch.cat(states), torch.cat(masks)


@torch.no_grad()
def fuse(model: FragVCPModel, base_tokens: torch.Tensor, drug_states: torch.Tensor, kpm: torch.Tensor):
    """Pair-specific part of the forward: cross-attend the drug into the cell tokens."""
    pert = base_tokens
    for i, (cross, self_blk) in enumerate(zip(model.cross_blocks, model.perturbation_blocks)):
        pert = cross(pert, drug_states[:, i], key_padding_mask=kpm)
        pert = self_blk(pert)
    pert = model.final_norm(pert)
    return model.delta_decoder(pert), pert[:, 0]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gdsc_dir", type=str, required=True, help="output of build_gdsc.py")
    p.add_argument("--drug_feat_dir", type=str, required=True, help="output of build_drug_features.py")
    p.add_argument("--checkpoint", type=str, default=str(ROOT / "src/fragvc_p/weights/best_model.pt"))
    p.add_argument("--lincs_h5", type=str, default=str(ROOT / "data/LINCS2020/processed_data.h5"))
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--align", type=str, default="zmatch", choices=["zmatch", "global", "quantile"])
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--verify", type=int, default=64, help="pairs to check against the plain forward (0 = skip)")
    p.add_argument("--pair_scope", choices=["observed", "missing", "all"], default="observed",
                   help="cache observed pairs, unmeasured cell-drug pairs, or their full Cartesian grid")
    args = p.parse_args()

    gdsc_dir, out_dir = Path(args.gdsc_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    observed_pairs = pd.read_csv(gdsc_dir / "pairs.csv")
    cells = (gdsc_dir / "cells.txt").read_text().split()
    cell_expr = np.load(gdsc_dir / "cell_expr.npy")
    cell2idx = {c: i for i, c in enumerate(cells)}
    drugs = sorted(observed_pairs.smiles.unique())
    drug2idx = {s: i for i, s in enumerate(drugs)}
    if args.pair_scope == "observed":
        pairs = observed_pairs
    else:
        drug_meta = observed_pairs[["smiles", "drug_name"]].drop_duplicates("smiles")
        grid = pd.MultiIndex.from_product(
            [cells, drugs], names=["model_id", "smiles"]
        ).to_frame(index=False)
        grid = grid.merge(drug_meta, on="smiles", validate="many_to_one")
        grid = grid.merge(
            observed_pairs[["model_id", "smiles", "ln_ic50"]],
            on=["model_id", "smiles"], how="left", validate="one_to_one",
        )
        pairs = grid.loc[grid.ln_ic50.isna()].copy() if args.pair_scope == "missing" else grid
    print(f"[data:{args.pair_scope}] {len(pairs)} pairs | {len(cells)} cells | "
          f"{len(drugs)} drugs", flush=True)

    # ---- backbone ---------------------------------------------------------------
    payload = torch.load(args.checkpoint, map_location="cpu")
    if isinstance(payload.get("config"), dict):
        allowed = set(inspect.signature(FragVCPConfig).parameters)
        config_values = {k: v for k, v in payload["config"].items() if k in allowed}
        ignored = sorted(set(payload["config"]) - allowed)
        if ignored:
            print(f"[checkpoint] ignoring legacy config fields: {ignored}", flush=True)
        config = FragVCPConfig(**config_values)
    else:
        config = FragVCPConfig()
    model = FragVCPModel(config)
    model.load_state_dict(payload["model_state"])
    model.eval().to(device)

    with h5py.File(args.lincs_h5, "r") as h:
        lincs_x1 = h["x1"][:]
        bin_edges = compute_gene_bin_edges(lincs_x1, h["x2"][:], config.gene_num_bins)
    x1_aligned = align_expression(cell_expr.astype(np.float64), lincs_x1, args.align)
    x1_binned = digitize_expression(x1_aligned, bin_edges)
    print(f"[align:{args.align}] x1 mean={x1_aligned.mean():.3f} sd={x1_aligned.std():.3f} | "
          f"bin mean={x1_binned.mean():.1f} (LINCS train bin mean="
          f"{digitize_expression(lincs_x1[:5000], bin_edges).mean():.1f})", flush=True)

    # ---- drug feature tensors ----------------------------------------------------
    import pickle

    emb = pickle.load(open(Path(args.drug_feat_dir) / "kpgt_emb2304.pkl", "rb"))
    nds = pickle.load(open(Path(args.drug_feat_dir) / "kpgt_nodes.pkl", "rb"))
    missing = [s for s in drugs if s not in emb or s not in nds]
    if missing:
        raise SystemExit(f"{len(missing)} SMILES lack KPGT features, e.g. {missing[:3]}")
    node_feats = np.zeros((len(drugs), config.max_kpgt_nodes, config.kpgt_node_dim), dtype=np.float16)
    node_mask = np.zeros((len(drugs), config.max_kpgt_nodes), dtype=bool)
    for i, s in enumerate(drugs):
        nd = np.asarray(nds[s], dtype=np.float16)[: config.max_kpgt_nodes]
        node_feats[i, : nd.shape[0]] = nd
        node_mask[i, : nd.shape[0]] = True
    feats = {
        "drug_feature": np.stack([np.asarray(emb[s], dtype=np.float32) for s in drugs]),
        "fragment": np.stack([smiles_to_fragment_ecfp_features(
            s, max_tokens=config.max_fragment_tokens,
            fp_bits=config.fragment_fp_bits, fp_radius=config.fragment_fp_radius) for s in drugs]).astype(np.float32),
        "node_feats": node_feats,
        "node_mask": node_mask,
    }

    print("[encode] cells ...", flush=True)
    base_tokens = encode_cells(model, x1_binned, device, args.batch)
    print(f"[encode] base_tokens {tuple(base_tokens.shape)}", flush=True)
    print("[encode] drugs ...", flush=True)
    drug_states, drug_kpm = encode_drugs(model, feats, device, args.batch)
    print(f"[encode] drug_states {tuple(drug_states.shape)}", flush=True)

    ci = pairs.model_id.map(cell2idx).to_numpy()
    di = pairs.smiles.map(drug2idx).to_numpy()

    n = len(pairs)
    delta = np.empty((n, config.n_genes), dtype=np.float16)
    pert_cls = np.empty((n, config.model_dim), dtype=np.float16)
    import time

    t0 = time.time()
    with torch.no_grad():
        for i in range(0, n, args.batch):
            sl = slice(i, min(i + args.batch, n))
            bt = base_tokens[ci[sl]].to(device).float()
            ds = drug_states[di[sl]].to(device).float()
            km = drug_kpm[di[sl]].to(device)
            d, c = fuse(model, bt, ds, km)
            delta[sl] = d.half().cpu().numpy()
            pert_cls[sl] = c.half().cpu().numpy()
            if (i // args.batch) % 200 == 0:
                done = min(i + args.batch, n)
                rate = done / max(time.time() - t0, 1e-9)
                print(f"  {done}/{n}  {rate:.0f} pairs/s  eta {(n - done) / max(rate, 1e-9) / 60:.1f} min", flush=True)

    # ---- verification against the plain forward ---------------------------------
    max_err = None
    if args.verify > 0:
        rng = np.random.default_rng(0)
        sel = rng.choice(n, size=min(args.verify, n), replace=False)
        with torch.no_grad():
            x1_t = torch.from_numpy(x1_aligned[ci[sel]]).to(device)
            out = model(
                x1=x1_t,
                drug_feature=torch.from_numpy(feats["drug_feature"][di[sel]]).to(device),
                x1_binned=torch.from_numpy(x1_binned[ci[sel]]).to(device),
                drug_fragment_features=torch.from_numpy(feats["fragment"][di[sel]]).to(device),
                drug_node_feats=torch.from_numpy(feats["node_feats"][di[sel]]).float().to(device),
                drug_node_mask=torch.from_numpy(feats["node_mask"][di[sel]]).to(device),
            )
        ref = out["delta_pred"].cpu().numpy()
        max_err = float(np.max(np.abs(ref - delta[sel].astype(np.float32))))
        print(f"[verify] max |cached - forward| over {len(sel)} pairs = {max_err:.5f} "
              f"(delta sd = {ref.std():.4f})", flush=True)
        if max_err > 0.05:
            raise SystemExit("cached fast path disagrees with model.forward -- aborting")

    # ---- drug vector (final state: first token + masked mean) --------------------
    final = drug_states[:, -1].float()
    valid = (~drug_kpm).float().unsqueeze(-1)
    pooled = (final * valid).sum(1) / valid.sum(1).clamp(min=1)
    drug_vec = torch.cat([final[:, 0], pooled], dim=-1).numpy().astype(np.float32)

    np.save(out_dir / "cell_basal.npy", cell_expr.astype(np.float32))
    np.save(out_dir / "cell_x1.npy", x1_aligned.astype(np.float32))
    np.save(out_dir / "drug_vec.npy", drug_vec)
    np.save(out_dir / "delta.npy", delta)
    np.save(out_dir / "pert_cls.npy", pert_cls)
    idx = pairs[["model_id", "smiles", "drug_name", "ln_ic50"]].copy()
    idx["cell_idx"] = ci
    idx["drug_idx"] = di
    idx.to_csv(out_dir / "pairs_index.csv", index=False)
    json.dump({
        "align": args.align,
        "pair_scope": args.pair_scope,
        "checkpoint": args.checkpoint,
        "n_pairs": int(n), "n_cells": int(len(cells)), "n_drugs": int(len(drugs)),
        "verify_max_err": max_err,
        "delta_std": float(delta.astype(np.float32).std()),
        "x1_aligned_mean": float(x1_aligned.mean()), "x1_aligned_std": float(x1_aligned.std()),
    }, open(out_dir / "precompute_meta.json", "w"), indent=2)
    print("[done]", out_dir, flush=True)


if __name__ == "__main__":
    main()
