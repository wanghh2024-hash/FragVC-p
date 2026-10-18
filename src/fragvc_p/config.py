from __future__ import annotations

from dataclasses import asdict, dataclass, fields


@dataclass
class FragVCPConfig:
    """FragVC-P hyperparameters."""

    n_genes: int = 978
    drug_feature_dim: int = 2304  # KPGT embedding: fp_vn | md_vn | readout (768 each)

    model_dim: int = 384
    num_heads: int = 8
    num_cell_layers: int = 3
    num_drug_layers: int = 5
    num_fusion_layers: int = 4
    ff_multiplier: int = 4
    dropout: float = 0.1
    layer_norm_eps: float = 1e-5

    gene_num_bins: int = 128

    kpgt_block_dims: tuple[int, int, int] = (768, 768, 768)
    kpgt_node_dim: int = 768
    max_kpgt_nodes: int = 64  # padding cap on bond/triplet tokens
    max_fragment_tokens: int = 24
    fragment_fp_bits: int = 1024
    fragment_fp_radius: int = 2

    delta_scale: float = 1.0

    drug_feature_source: str = "table_then_kpgt"
    kpgt_checkpoint_path: str | None = None
    kpgt_repo_path: str | None = None

    # --- Ablation switches. The defaults below reproduce the frozen base model
    # exactly; every non-default value removes or replaces one semantic component.
    #
    # drug_token_mode  "multigranular" (Full) | "local_only" (Multi-only)
    # cell_repr_mode   "gene_tokens" (per-gene sequence) | "global_vector" (MLP over x1)
    # predict_mode     "residual" (x2 = x1 + gamma*delta) | "direct" (predict x2)
    # drug_blind       zero out every drug input
    # The two compatibility fields remain because they are serialized in the
    # retained checkpoints; formal runs require None and "cross_attn".
    drug_bottleneck_dim: int | None = None
    drug_token_mode: str = "multigranular"
    cell_repr_mode: str = "gene_tokens"
    fusion_mode: str = "cross_attn"
    predict_mode: str = "residual"
    drug_blind: bool = False
    # Inject an explicitly aligned drug signal into known target-gene queries
    # immediately before gene-to-drug cross-attention.
    target_aligned_drug_signal: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "FragVCPConfig":
        """Load a config while ignoring fields from retired experimental branches."""
        valid = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in values.items() if key in valid})
