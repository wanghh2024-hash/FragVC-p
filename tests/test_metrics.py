"""Numerical checks on the evaluation metrics used throughout the paper."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from fragvc_p.metrics import (
    mae_global,
    pearson_per_sample,
    precision_at_k_per_sample,
    rmse_global,
    rmse_per_sample,
    spearman_per_sample,
    wasserstein_per_gene_mean,
)


@pytest.fixture
def paired_profiles() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    true = rng.normal(size=(16, 978)).astype(np.float32)
    pred = (0.7 * true + 0.3 * rng.normal(size=true.shape)).astype(np.float32)
    return pred, true


def test_pearson_matches_scipy(paired_profiles):
    pred, true = paired_profiles
    ours = pearson_per_sample(pred, true)
    theirs = np.array([stats.pearsonr(p, t)[0] for p, t in zip(pred, true)])
    np.testing.assert_allclose(ours, theirs, atol=1e-6)


def test_pearson_is_invariant_to_positive_affine_rescaling(paired_profiles):
    pred, true = paired_profiles
    baseline = pearson_per_sample(pred, true)
    rescaled = pearson_per_sample(3.0 * pred + 5.0, true)
    np.testing.assert_allclose(baseline, rescaled, atol=1e-5)


def test_pearson_of_identical_profiles_is_one(paired_profiles):
    _, true = paired_profiles
    np.testing.assert_allclose(pearson_per_sample(true, true), 1.0, atol=1e-5)


def test_pearson_of_constant_prediction_is_zero_not_nan():
    """A flat prediction has no variance; the eps term must keep this finite."""
    true = np.random.default_rng(1).normal(size=(4, 978)).astype(np.float32)
    flat = np.zeros_like(true)
    values = pearson_per_sample(flat, true)
    assert np.isfinite(values).all()
    np.testing.assert_allclose(values, 0.0, atol=1e-6)


def test_spearman_matches_scipy(paired_profiles):
    pred, true = paired_profiles
    ours = spearman_per_sample(pred, true)
    theirs = np.array([stats.spearmanr(t, p)[0] for p, t in zip(pred, true)])
    np.testing.assert_allclose(ours, theirs, atol=1e-6)


def test_rmse_and_mae_are_zero_for_exact_predictions(paired_profiles):
    _, true = paired_profiles
    assert rmse_global(true, true) == pytest.approx(0.0, abs=1e-7)
    assert mae_global(true, true) == pytest.approx(0.0, abs=1e-7)
    np.testing.assert_allclose(rmse_per_sample(true, true), 0.0, atol=1e-7)


def test_rmse_global_equals_root_mean_of_per_sample_squares(paired_profiles):
    pred, true = paired_profiles
    per_sample = rmse_per_sample(pred, true)
    assert rmse_global(pred, true) == pytest.approx(float(np.sqrt(np.mean(per_sample**2))), rel=1e-5)


def test_precision_at_k_is_perfect_when_prediction_preserves_ranking(paired_profiles):
    _, true = paired_profiles
    scores = precision_at_k_per_sample(true, true, k=20, num_ref=100)
    assert scores.shape == (true.shape[0], 2)
    np.testing.assert_allclose(scores, 1.0, atol=1e-6)


def test_precision_at_k_stays_within_unit_interval(paired_profiles):
    pred, true = paired_profiles
    scores = precision_at_k_per_sample(pred, true, k=20, num_ref=100)
    assert scores.min() >= 0.0 and scores.max() <= 1.0


def test_wasserstein_is_zero_for_identical_distributions(paired_profiles):
    _, true = paired_profiles
    assert wasserstein_per_gene_mean(true, true) == pytest.approx(0.0, abs=1e-7)
