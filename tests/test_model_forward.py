"""Shape and wiring checks on the model, on random tensors and without any data file."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from fragvc_p.config import FragVCPConfig  # noqa: E402
from fragvc_p.model import FragVCPModel  # noqa: E402

BATCH = 2


def small_config(**overrides) -> FragVCPConfig:
    """A deliberately small model: the wiring is what is under test, not the capacity."""
    config = FragVCPConfig(
        model_dim=32, num_heads=4, num_cell_layers=1, num_drug_layers=1,
        num_fusion_layers=1, max_kpgt_nodes=8, max_fragment_tokens=4, fragment_fp_bits=64,
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def random_batch(config: FragVCPConfig) -> dict:
    generator = torch.Generator().manual_seed(0)
    return {
        "x1": torch.randn(BATCH, config.n_genes, generator=generator),
        "drug_feature": torch.randn(BATCH, config.drug_feature_dim, generator=generator),
        "x1_binned": torch.randint(0, config.gene_num_bins, (BATCH, config.n_genes), generator=generator),
        "drug_fragment_features": torch.randn(
            BATCH, config.max_fragment_tokens, config.fragment_fp_bits, generator=generator),
        "drug_node_feats": torch.randn(
            BATCH, config.max_kpgt_nodes, config.kpgt_node_dim, generator=generator),
        "drug_node_mask": torch.ones(BATCH, config.max_kpgt_nodes, dtype=torch.bool),
    }


def forward(config: FragVCPConfig) -> dict:
    model = FragVCPModel(config).eval()
    batch = random_batch(config)
    with torch.no_grad():
        return model(
            batch["x1"], batch["drug_feature"], x1_binned=batch["x1_binned"],
            drug_fragment_features=batch["drug_fragment_features"],
            drug_node_feats=batch["drug_node_feats"], drug_node_mask=batch["drug_node_mask"],
        )


def test_forward_returns_finite_outputs_of_the_expected_shape():
    config = small_config()
    output = forward(config)
    assert output["delta_pred"].shape == (BATCH, config.n_genes)
    assert torch.isfinite(output["delta_pred"]).all()


def test_baseline_reconstruction_head_is_present():
    """The third loss term supervises x1 reconstruction, so the head must emit it."""
    config = small_config()
    output = forward(config)
    assert "x1_pred" in output or "x1_recon" in output, sorted(output)


@pytest.mark.parametrize("field,value", [
    ("cell_repr_mode", "global_vector"),
    ("predict_mode", "direct"),
    ("drug_blind", True),
    ("drug_token_mode", "local_only"),
])
def test_every_ablation_switch_still_produces_a_prediction(field, value):
    """Each switch in ABLATION_PRESETS must stay runnable, not only parseable."""
    config = small_config(**{field: value})
    output = forward(config)
    assert output["delta_pred"].shape == (BATCH, config.n_genes)
    assert torch.isfinite(output["delta_pred"]).all()


def test_config_round_trips_through_its_dict_form():
    config = small_config()
    assert FragVCPConfig.from_dict(config.to_dict()).to_dict() == config.to_dict()


def test_config_ignores_fields_from_retired_branches():
    values = small_config().to_dict() | {"a_field_that_no_longer_exists": 1}
    assert FragVCPConfig.from_dict(values).model_dim == 32
