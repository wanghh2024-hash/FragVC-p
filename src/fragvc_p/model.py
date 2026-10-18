from __future__ import annotations

import torch
from torch import nn

from .config import FragVCPConfig


def _ff_hidden_dim(model_dim: int, multiplier: int) -> int:
    return int(model_dim * multiplier)


class FeedForward(nn.Module):
    def __init__(self, model_dim: int, multiplier: int, dropout: float) -> None:
        super().__init__()
        hidden_dim = _ff_hidden_dim(model_dim, multiplier)
        self.net = nn.Sequential(
            nn.Linear(model_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, model_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SelfAttentionBlock(nn.Module):
    def __init__(self, model_dim: int, num_heads: int, dropout: float, ff_multiplier: int, eps: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(model_dim, eps=eps)
        self.attn = nn.MultiheadAttention(model_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(model_dim, eps=eps)
        self.ff = FeedForward(model_dim, ff_multiplier, dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        attn_in = self.norm1(x)
        attn_out, attn_weights = self.attn(
            attn_in,
            attn_in,
            attn_in,
            key_padding_mask=key_padding_mask,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        if return_attention:
            return x, attn_weights
        return x


class CrossAttentionBlock(nn.Module):
    def __init__(self, model_dim: int, num_heads: int, dropout: float, ff_multiplier: int, eps: float) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(model_dim, eps=eps)
        self.norm_kv = nn.LayerNorm(model_dim, eps=eps)
        self.attn = nn.MultiheadAttention(model_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(model_dim, eps=eps)
        self.ff = FeedForward(model_dim, ff_multiplier, dropout)

    def forward(
        self,
        q_tokens: torch.Tensor,
        kv_tokens: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        q_in = self.norm_q(q_tokens)
        kv_in = self.norm_kv(kv_tokens)
        attn_out, attn_weights = self.attn(
            q_in,
            kv_in,
            kv_in,
            key_padding_mask=key_padding_mask,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        x = q_tokens + attn_out
        x = x + self.ff(self.norm_ff(x))
        if return_attention:
            return x, attn_weights
        return x


class GeneExpressionTokenizer(nn.Module):
    """Cell tokens: per-gene embedding + bin embedding + CLS + positional embedding."""

    def __init__(
        self,
        n_genes: int,
        model_dim: int,
        dropout: float,
        num_bins: int,
    ) -> None:
        super().__init__()
        self.n_genes = n_genes
        self.num_bins = num_bins
        self.gene_embed = nn.Embedding(n_genes, model_dim)
        self.bin_embed = nn.Embedding(num_bins, model_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, model_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_genes + 1, model_dim))
        self.dropout = nn.Dropout(dropout)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x_binned: torch.Tensor) -> torch.Tensor:
        gene_ids = torch.arange(self.n_genes, device=x_binned.device).unsqueeze(0).expand(x_binned.shape[0], -1)
        gene_tokens = self.gene_embed(gene_ids)
        tokens = gene_tokens + self.bin_embed(x_binned.clamp(0, self.num_bins - 1))
        cls_token = self.cls_token.expand(x_binned.shape[0], -1, -1)
        tokens = torch.cat([cls_token, tokens], dim=1)
        tokens = tokens + self.pos_embed[:, : tokens.shape[1]]
        return self.dropout(tokens)


DRUG_TOKEN_MODES = ("multigranular", "local_only")


class HybridDrugTokenEncoder(nn.Module):
    """Drug tokens: global + fp + md + per-node bond/triplet tokens + fragment tokens,
    with a 5-way token-type embedding. Padded bond tokens are masked.

    ``token_mode`` selects Full or Multi-only. Both retain fp/md, bond, and
    fragment tokens; Multi-only removes the pooled whole-molecule token.
    """

    def __init__(
        self,
        drug_feature_dim: int,
        model_dim: int,
        block_dims: tuple[int, int, int],
        max_kpgt_nodes: int,
        kpgt_node_dim: int,
        max_fragment_tokens: int,
        fragment_fp_bits: int,
        num_heads: int,
        num_layers: int,
        ff_multiplier: int,
        dropout: float,
        eps: float,
        token_mode: str = "multigranular",
    ) -> None:
        super().__init__()
        if token_mode not in DRUG_TOKEN_MODES:
            raise ValueError(f"drug_token_mode must be one of {DRUG_TOKEN_MODES}, got {token_mode!r}")
        self.token_mode = token_mode
        self.use_global = token_mode != "local_only"
        self.use_fpmd = True
        self.use_bond = True
        self.use_fragment = True

        self.drug_feature_dim = drug_feature_dim
        self.block_dims = tuple(int(d) for d in block_dims)
        if len(self.block_dims) != 3 or sum(self.block_dims) != drug_feature_dim:
            raise ValueError(
                f"kpgt_block_dims {self.block_dims} must be 3 blocks summing to drug_feature_dim ({drug_feature_dim})."
            )
        self.max_kpgt_nodes = int(max_kpgt_nodes)
        self.max_fragment_tokens = int(max_fragment_tokens)

        if self.use_global:
            self.global_proj = nn.Linear(drug_feature_dim, model_dim)
        self.fp_proj = nn.Linear(self.block_dims[0], model_dim)
        self.md_proj = nn.Linear(self.block_dims[1], model_dim)
        self.node_proj = nn.Linear(int(kpgt_node_dim), model_dim)
        self.fragment_proj = nn.Linear(fragment_fp_bits, model_dim)

        # Bond/triplet tokens are the only padded ones; derive the offset from
        # the actual token groups. local_only has no pooled global token.
        self.node_offset = (1 if self.use_global else 0) + 2
        total_tokens = self.node_offset + self.max_kpgt_nodes + self.max_fragment_tokens
        self.total_tokens = total_tokens
        self.pos_embed = nn.Parameter(torch.zeros(1, total_tokens, model_dim))
        # Token types: 0=global, 1=fp, 2=md, 3=bond/triplet, 4=fragment.
        self.type_embed = nn.Embedding(5, model_dim)
        type_ids = torch.full((total_tokens,), 4, dtype=torch.long)  # default = fragment
        cursor = 0
        if self.use_global:
            type_ids[cursor] = 0
            cursor += 1
        type_ids[cursor] = 1
        type_ids[cursor + 1] = 2
        type_ids[self.node_offset : self.node_offset + self.max_kpgt_nodes] = 3
        self.register_buffer("type_ids", type_ids)
        self.blocks = nn.ModuleList(
            [SelfAttentionBlock(model_dim, num_heads, dropout, ff_multiplier, eps) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.type_embed.weight, std=0.02)

    def forward(
        self,
        drug_feature: torch.Tensor,
        drug_fragment_features: torch.Tensor,
        drug_node_feats: torch.Tensor,
        drug_node_mask: torch.Tensor,
        return_attention: bool = False,
    ):
        d0, d1 = self.block_dims[0], self.block_dims[1]
        parts = []
        if self.use_global:
            parts.append(self.global_proj(drug_feature[:, : self.drug_feature_dim]).unsqueeze(1))
        parts.append(self.fp_proj(drug_feature[:, :d0]).unsqueeze(1))
        parts.append(self.md_proj(drug_feature[:, d0 : d0 + d1]).unsqueeze(1))
        parts.append(self.node_proj(drug_node_feats.float()))  # (B, max_kpgt_nodes, model_dim)
        parts.append(self.fragment_proj(drug_fragment_features.float()))  # (B, max_fragment_tokens, model_dim)

        tokens = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        tokens = self.dropout(tokens + self.pos_embed + self.type_embed(self.type_ids).unsqueeze(0))

        # Mask padded bond/triplet tokens; the offset depends on whether fp/md are present.
        key_padding_mask = torch.zeros(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        key_padding_mask[:, self.node_offset : self.node_offset + self.max_kpgt_nodes] = ~drug_node_mask.bool()

        attn_maps: list[torch.Tensor] = []
        for block in self.blocks:
            if return_attention:
                tokens, attn_weights = block(tokens, key_padding_mask=key_padding_mask, return_attention=True)
                attn_maps.append(attn_weights)
            else:
                tokens = block(tokens, key_padding_mask=key_padding_mask)
        if return_attention:
            return tokens, attn_maps, key_padding_mask
        return tokens, key_padding_mask


class CellVectorTokenizer(nn.Module):
    """Ablation stand-in for GeneExpressionTokenizer: the whole expression profile
    is encoded by an MLP into a single token, i.e. an undifferentiated global vector
    with no per-gene identity and no gene-gene attention."""

    def __init__(self, n_genes: int, model_dim: int, dropout: float) -> None:
        super().__init__()
        self.n_genes = n_genes
        self.net = nn.Sequential(
            nn.Linear(n_genes, model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim, model_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x1: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.net(x1).unsqueeze(1))  # (B, 1, model_dim)


class GeneProfileDecoder(nn.Module):
    def __init__(self, model_dim: int, n_genes: int) -> None:
        super().__init__()
        self.n_genes = n_genes
        self.proj = nn.Linear(model_dim, 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        gene_tokens = tokens[:, 1 : self.n_genes + 1]
        return self.proj(gene_tokens).squeeze(-1)


class GeneVectorDecoder(nn.Module):
    """Decoder paired with CellVectorTokenizer: one token -> all n_genes outputs."""

    def __init__(self, model_dim: int, n_genes: int) -> None:
        super().__init__()
        self.n_genes = n_genes
        self.proj = nn.Linear(model_dim, n_genes)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.proj(tokens[:, 0])


class FragVCPModel(nn.Module):
    """Cell tokens + drug tokens fused by [drug self-attn -> cross-attn -> cell self-attn], then a delta head."""

    def __init__(
        self,
        config: FragVCPConfig | None = None,
    ) -> None:
        super().__init__()
        c = config or FragVCPConfig()
        self.config = c

        if c.cell_repr_mode not in {"gene_tokens", "global_vector"}:
            raise ValueError(f"cell_repr_mode must be 'gene_tokens' or 'global_vector', got {c.cell_repr_mode!r}")
        if c.fusion_mode != "cross_attn":
            raise ValueError(f"Only the formal cross-attention setting is supported, got fusion_mode={c.fusion_mode!r}")
        if c.drug_bottleneck_dim is not None:
            raise ValueError("drug_bottleneck_dim is not part of the formal ablation set and must be None")
        if c.predict_mode not in {"residual", "direct"}:
            raise ValueError(f"predict_mode must be 'residual' or 'direct', got {c.predict_mode!r}")

        self.gene_tokens_mode = c.cell_repr_mode == "gene_tokens"
        if c.target_aligned_drug_signal and not self.gene_tokens_mode:
            raise ValueError("Target-aligned drug signals require cell_repr_mode='gene_tokens'")
        if self.gene_tokens_mode:
            self.cell_tokenizer = GeneExpressionTokenizer(
                c.n_genes,
                c.model_dim,
                c.dropout,
                c.gene_num_bins,
            )
            decoder_cls = GeneProfileDecoder
        else:
            self.cell_tokenizer = CellVectorTokenizer(c.n_genes, c.model_dim, c.dropout)
            decoder_cls = GeneVectorDecoder
        self.base_decoder = decoder_cls(c.model_dim, c.n_genes)
        self.delta_decoder = decoder_cls(c.model_dim, c.n_genes)

        self.cell_encoder = nn.ModuleList(
            [SelfAttentionBlock(c.model_dim, c.num_heads, c.dropout, c.ff_multiplier, c.layer_norm_eps) for _ in range(c.num_cell_layers)]
        )
        self.drug_encoder = HybridDrugTokenEncoder(
            drug_feature_dim=c.drug_feature_dim,
            model_dim=c.model_dim,
            block_dims=c.kpgt_block_dims,
            max_kpgt_nodes=c.max_kpgt_nodes,
            kpgt_node_dim=c.kpgt_node_dim,
            max_fragment_tokens=c.max_fragment_tokens,
            fragment_fp_bits=c.fragment_fp_bits,
            num_heads=c.num_heads,
            num_layers=c.num_drug_layers,
            ff_multiplier=c.ff_multiplier,
            dropout=c.dropout,
            eps=c.layer_norm_eps,
            token_mode=c.drug_token_mode,
        )
        self.cross_blocks = nn.ModuleList(
            [CrossAttentionBlock(c.model_dim, c.num_heads, c.dropout, c.ff_multiplier, c.layer_norm_eps) for _ in range(c.num_fusion_layers)]
        )
        self.perturbation_blocks = nn.ModuleList(
            [SelfAttentionBlock(c.model_dim, c.num_heads, c.dropout, c.ff_multiplier, c.layer_norm_eps) for _ in range(c.num_fusion_layers)]
        )
        # Drug co-evolution: drug self-attention per fusion layer.
        self.drug_self_blocks = nn.ModuleList(
            [SelfAttentionBlock(c.model_dim, c.num_heads, c.dropout, c.ff_multiplier, c.layer_norm_eps) for _ in range(c.num_fusion_layers)]
        )
        self.final_norm = nn.LayerNorm(c.model_dim, eps=c.layer_norm_eps)
        if c.target_aligned_drug_signal:
            self.target_weight_proj = nn.Linear(1, c.model_dim)
            self.target_signal_proj = nn.Linear(c.model_dim, c.model_dim)

    def encode_cell(
        self,
        x1_binned: torch.Tensor,
        x1: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        # gene_tokens consumes the binned profile; global_vector consumes raw x1.
        tokens = self.cell_tokenizer(x1_binned if self.gene_tokens_mode else x1)
        attn_maps: list[torch.Tensor] = []
        for block in self.cell_encoder:
            if return_attention:
                tokens, attn_weights = block(tokens, return_attention=True)
                attn_maps.append(attn_weights)
            else:
                tokens = block(tokens)
        if return_attention:
            return tokens, attn_maps
        return tokens

    def forward(
        self,
        x1: torch.Tensor,
        drug_feature: torch.Tensor,
        x1_binned: torch.Tensor,
        drug_fragment_features: torch.Tensor,
        drug_node_feats: torch.Tensor,
        drug_node_mask: torch.Tensor,
        drug_target_mask: torch.Tensor | None = None,
        return_attention: bool = False,
        cell_only: bool = False,
    ) -> dict:
        if self.config.drug_blind:
            # Control arm: the drug pathway still runs, but carries no drug information.
            drug_feature = torch.zeros_like(drug_feature)
            drug_fragment_features = torch.zeros_like(drug_fragment_features)
            drug_node_feats = torch.zeros_like(drug_node_feats)

        if return_attention:
            base_tokens, cell_self_attn = self.encode_cell(x1_binned=x1_binned, x1=x1, return_attention=True)
            if cell_only:
                drug_tokens = None
                drug_self_attn = []
                drug_kpm = None
            else:
                drug_tokens, drug_self_attn, drug_kpm = self.drug_encoder(
                    drug_feature, drug_fragment_features, drug_node_feats, drug_node_mask, return_attention=True
                )
        else:
            base_tokens = self.encode_cell(x1_binned=x1_binned, x1=x1)
            if cell_only:
                drug_tokens = None
                drug_kpm = None
            else:
                drug_tokens, drug_kpm = self.drug_encoder(
                    drug_feature, drug_fragment_features, drug_node_feats, drug_node_mask
                )

        if cell_only:
            outputs = {
                "x1_recon": self.base_decoder(base_tokens),
                "delta_pred": torch.zeros_like(x1),
                "x2_pred": x1,
                "base_tokens": base_tokens,
                "drug_tokens": None,
                "pert_tokens": base_tokens,
            }
            return outputs

        pert_tokens = base_tokens
        drug_state = drug_tokens
        if self.config.target_aligned_drug_signal:
            if drug_target_mask is None:
                raise ValueError("target_aligned_drug_signal requires drug_target_mask")
            if drug_target_mask.shape != (x1.shape[0], self.config.n_genes):
                raise ValueError(
                    "drug_target_mask must have shape "
                    f"({x1.shape[0]}, {self.config.n_genes}), got {tuple(drug_target_mask.shape)}"
                )
            if self.config.drug_token_mode == "multigranular":
                global_drug = drug_state[:, :1]
            else:
                valid_drug_tokens = (~drug_kpm).unsqueeze(-1).to(drug_state.dtype)
                global_drug = (drug_state * valid_drug_tokens).sum(dim=1, keepdim=True)
                global_drug = global_drug / valid_drug_tokens.sum(dim=1, keepdim=True).clamp_min(1.0)
            cls_mask = torch.zeros(
                (drug_target_mask.shape[0], 1),
                dtype=drug_target_mask.dtype,
                device=drug_target_mask.device,
            )
            full_target_mask = torch.cat([cls_mask, drug_target_mask], dim=1)
            targeted_drug_signal = full_target_mask.unsqueeze(-1) * self.target_signal_proj(global_drug)
            target_bias = self.target_weight_proj(full_target_mask.unsqueeze(-1))
            pert_tokens = pert_tokens + target_bias + targeted_drug_signal
        cross_attn_maps: list[torch.Tensor] = []
        perturbation_self_attn_maps: list[torch.Tensor] = []
        drug_coevolve_attn_maps: list[torch.Tensor] = []
        for cross_block, self_block, drug_self_block in zip(self.cross_blocks, self.perturbation_blocks, self.drug_self_blocks):
            if return_attention:
                drug_state, drug_co_attn = drug_self_block(drug_state, key_padding_mask=drug_kpm, return_attention=True)
                drug_coevolve_attn_maps.append(drug_co_attn)
                pert_tokens, cross_attn = cross_block(pert_tokens, drug_state, key_padding_mask=drug_kpm, return_attention=True)
                cross_attn_maps.append(cross_attn)
                pert_tokens, pert_self_attn = self_block(pert_tokens, return_attention=True)
                perturbation_self_attn_maps.append(pert_self_attn)
            else:
                drug_state = drug_self_block(drug_state, key_padding_mask=drug_kpm)
                pert_tokens = cross_block(pert_tokens, drug_state, key_padding_mask=drug_kpm)
                pert_tokens = self_block(pert_tokens)
        pert_tokens = self.final_norm(pert_tokens)

        x1_recon = self.base_decoder(base_tokens)
        head_out = self.delta_decoder(pert_tokens)
        if self.config.predict_mode == "residual":
            delta_pred = head_out
            x2_pred = x1 + self.config.delta_scale * delta_pred
        else:
            # "direct": the head predicts x2 itself; delta is recovered so that the
            # loss and every metric downstream stay identical between the two modes.
            x2_pred = head_out
            delta_pred = x2_pred - x1

        outputs = {
            "x1_recon": x1_recon,
            "delta_pred": delta_pred,
            "x2_pred": x2_pred,
            "base_tokens": base_tokens,
            "drug_tokens": drug_state,
            "pert_tokens": pert_tokens,
        }
        if return_attention:
            outputs["attention_maps"] = {
                "cell_self": cell_self_attn,
                "drug_self": drug_self_attn,
                "cross": cross_attn_maps,
                "perturbation_self": perturbation_self_attn_maps,
                "drug_coevolve_self": drug_coevolve_attn_maps,
            }
        return outputs
