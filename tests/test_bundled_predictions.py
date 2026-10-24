"""Checks that run against the files committed to this repository, with no download.

These guard the only self-contained claim the repository makes on its own: that the
bundled MoA predictions reproduce the summary stored beside them.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fragvc_p.metrics import pearson_per_sample

ROOT = Path(__file__).resolve().parents[1]
MOA_ROOT = ROOT / "vision" / "data" / "moa"
MOA_SETS = (("plk", "PLK"), ("hsp90", "HSP90"))


@pytest.fixture(scope="module")
def summary() -> dict:
    return json.loads((MOA_ROOT / "fragvcp_full_metrics.json").read_text())


@pytest.mark.parametrize("moa,key", MOA_SETS)
def test_bundled_prediction_file_is_well_formed(moa, key, summary):
    data = np.load(MOA_ROOT / "predictions" / "fragvcp" / f"{moa}_fragvcp.npz", allow_pickle=False)
    assert {"delta_pred", "delta_true", "smiles", "sig", "split", "fold"} <= set(data.files)
    assert data["delta_pred"].shape == data["delta_true"].shape
    assert data["delta_pred"].shape[1] == 978
    assert data["delta_pred"].shape[0] == summary["rows"][key]["n_signatures"]
    assert np.isfinite(data["delta_pred"]).all()
    assert np.isfinite(data["delta_true"]).all()


@pytest.mark.parametrize("moa,key", MOA_SETS)
def test_bundled_predictions_reproduce_stored_metrics(moa, key, summary):
    data = np.load(MOA_ROOT / "predictions" / "fragvcp" / f"{moa}_fragvcp.npz", allow_pickle=False)
    correlations = pearson_per_sample(data["delta_pred"], data["delta_true"])
    expected = summary["rows"][key]
    assert float(correlations.mean()) == pytest.approx(expected["mean_pcc"], abs=1e-6)
    assert float(np.median(correlations)) == pytest.approx(expected["median_pcc"], abs=1e-6)


def test_demo_runs_and_reports_agreement():
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "moa_metrics_demo.py")],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "all sets agree with the stored summary" in result.stdout
