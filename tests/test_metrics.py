"""Unit tests for the core scoring/metrics functions (no network, no DICOM)."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vlm_eval import gemini_vlm
from vlm_eval.analyze import boot_ci, harrell_c
from vlm_eval.analyze_multislice import _mcnemar, _paired, _spearman, condition_metrics
from vlm_eval.faithfulness import audit_numbers
from vlm_eval.render import axial_feret_mm, multislice_indices
from vlm_eval.run_eval import select_sample

# --- Harrell's C -----------------------------------------------------------

def test_harrell_c_ties_count_half():
    # All scores tied: every comparable pair counts 0.5.
    assert harrell_c([10, 20, 30], [1, 1, 1], [5, 5, 5]) == 0.5


def test_harrell_c_censoring():
    # Patient 0 censored at t=10: only pair is (event at 20, at risk at 30).
    assert harrell_c([10, 20, 30], [0, 1, 1], [9, 2, 1]) == 1.0
    assert harrell_c([10, 20, 30], [0, 1, 1], [9, 1, 2]) == 0.0


def test_harrell_c_no_comparable_pairs_is_nan():
    assert math.isnan(harrell_c([10, 20], [0, 0], [1, 2]))


# --- Bootstrap CI ----------------------------------------------------------

def test_boot_ci_deterministic_and_brackets_mean():
    data = np.arange(1.0, 41.0)
    fn = lambda i: float(data[i].mean())  # noqa: E731
    lo, hi = boot_ci(fn, len(data), reps=500, seed=0)
    assert boot_ci(fn, len(data), reps=500, seed=0) == [lo, hi]
    assert lo < data.mean() < hi


def test_boot_ci_too_few_valid_resamples():
    lo, hi = boot_ci(lambda i: float("nan"), 10, reps=100)
    assert math.isnan(lo) and math.isnan(hi)


# --- Spearman / McNemar / paired errors ------------------------------------

def test_spearman_perfect_reverse_and_degenerate():
    assert _spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert _spearman([1, 2, 3, 4], [40, 30, 20, 10]) == -1.0
    assert math.isnan(_spearman([1, 2], [1, 2]))  # fewer than 3 pairs
    assert _spearman([1, 2, 3, np.nan], [1, 2, 3, 4]) == 1.0  # NaN dropped
    assert math.isnan(_spearman([3, 3, 3, 3], [1, 2, 3, 4]))  # constant input


def test_mcnemar_known_counts():
    single = pd.Series([True, True, True, False, True])
    multi = pd.Series([False, False, True, True, True])
    out = _mcnemar(single, multi)
    assert out["single_only_correct"] == 2
    assert out["multi_only_correct"] == 1
    # Exact two-sided binomial p for min(2,1)=1 of 3 discordant pairs.
    assert out["mcnemar_exact_p"] == pytest.approx(1.0)
    same = _mcnemar(single, single)
    assert same["mcnemar_exact_p"] == 1.0


def test_paired_error_comparison():
    single = pd.Series([2.0, 2.0, 2.0, 2.0])
    multi = pd.Series([1.0, 1.0, 3.0, 1.0])
    out = _paired(pd.DataFrame(), single, multi)
    assert out["mean_abs_error_single"] == 2.0
    assert out["mean_abs_error_multi"] == 1.5
    assert out["mean_diff_multi_minus_single"] == -0.5
    assert out["frac_patients_multi_better"] == 0.75
    assert out["frac_patients_multi_worse"] == 0.25
    assert 0.0 <= out["wilcoxon_p"] <= 1.0


def test_condition_metrics_on_synthetic_rows():
    n = 10
    df = pd.DataFrame({
        "gt_diameter_cm": np.linspace(2, 11, n),
        "shape_volume_cm3": np.linspace(10, 100, n),
        "image_side": ["left_half"] * n,
        "cox_percentile": np.linspace(5, 95, n),
        "Survival.time": np.linspace(100, 1000, n),
        "deadstatus.event": [1] * n,
        "fo_std": np.linspace(1, 2, n),
        "fo_entropy": np.linspace(1, 2, n),
        "shape_sphericity_proxy": np.linspace(0.1, 1.0, n),
        # Perfect diameter, 60% of the volume, exact side, exact risk.
        "single_max_axial_diameter_cm": np.linspace(2, 11, n),
        "single_estimated_volume_cm3": np.linspace(6, 60, n),
        "single_image_side": ["left_half"] * n,
        "single_risk_percentile_0to100": np.linspace(5, 95, n),
        "single_heterogeneity_1to5": list(range(1, n + 1)),
        "single_spiculation_1to5": list(range(1, n + 1)),
        "single_confidence_0to1": np.linspace(0.8, 0.95, n),
    })
    m = condition_metrics(df, "single")
    assert m["diameter"]["mae_cm"] == 0.0
    assert m["diameter"]["spearman"] == pytest.approx(1.0)
    assert m["volume"]["median_ratio_vlm_over_gt"] == pytest.approx(0.6)
    assert m["volume"]["frac_within_2x"] == 1.0
    assert m["image_side_accuracy"] == 1.0
    assert m["risk"]["mae_percentile_points"] == 0.0
    assert m["risk"]["range"] == [5.0, 95.0]
    assert m["confidence_mean"] == pytest.approx(0.875)


# --- Faithfulness number audit ---------------------------------------------

def test_audit_numbers_rounding_and_units():
    src = {"age": 70.0, "shape_volume_cm3": 50.4, "shape_max_diameter_mm": 63.0}
    a = audit_numbers("Age 70, volume 50 cm3, diameter 6.3 cm.", src)
    assert a["n_numbers"] == 3
    assert a["unsupported"] == []
    b = audit_numbers("Volume 50 cm³, risk 88 percent.", src)
    assert b["unsupported"] == [88.0]


def test_audit_numbers_ignores_non_numeric_source():
    a = audit_numbers("Stage III, volume 50.", {"stage": "III", "v": 50.0})
    assert a["n_numbers"] == 1 and a["n_supported"] == 1


# --- Rendering geometry ------------------------------------------------------

def test_feret_anisotropic_spacing_and_empty_mask():
    m = np.zeros((10, 10), bool)
    assert math.isnan(axial_feret_mm(m, [1.0, 1.0]))
    m[0, 0] = m[3, 4] = True
    # dy = 3 rows * 2 mm, dx = 4 cols * 1 mm -> sqrt(36 + 16)
    assert axial_feret_mm(m, [2.0, 1.0]) == pytest.approx(math.sqrt(52.0))
    single = np.zeros((5, 5), bool)
    single[2, 2] = True
    assert axial_feret_mm(single, [1.0, 1.0]) == 0.0


def test_multislice_indices_custom_offsets_and_upper_clamp():
    m = np.zeros((4, 4, 21), bool)
    m[1:3, 1:3, 18] = True  # largest area near the superior edge
    center, zs = multislice_indices(m, dz=3.0)
    assert center == 18
    assert zs == [8, 13, 18, 20, 20]  # clamped at the last slice
    _, zs2 = multislice_indices(m, dz=5.0, offsets_mm=(0.0, 10.0))
    assert zs2 == [18, 20]


# --- Stratified sampling -----------------------------------------------------

def test_select_sample_stratified_and_deterministic(tmp_path):
    n = 50
    feats = pd.DataFrame({
        "PatientID": [f"P{i:03d}" for i in range(n)],
        "shape_volume_cm3": np.linspace(1, 500, n),
    })
    risk = pd.DataFrame({
        "PatientID": feats["PatientID"],
        "risk_clinical": np.linspace(0, 1, n),
        "risk_clinical_plus_imaging": np.linspace(0, 2, n),
    })
    f_csv, r_csv = tmp_path / "features.csv", tmp_path / "risk.csv"
    feats.to_csv(f_csv, index=False)
    risk.to_csv(r_csv, index=False)
    a = select_sample(f_csv, r_csv, n_per_quintile=2, seed=42)
    b = select_sample(f_csv, r_csv, n_per_quintile=2, seed=42)
    assert a["PatientID"].tolist() == b["PatientID"].tolist()
    assert len(a) == 10
    assert a.groupby("volume_quintile").size().eq(2).all()
    assert a["cox_percentile"].between(0, 100).all()
    assert a["shape_volume_cm3"].is_monotonic_increasing


# --- Gemini client guards (no network) ---------------------------------------

def test_generate_rejects_mismatched_labels():
    with pytest.raises(ValueError):
        gemini_vlm.generate("prompt", image_pngs=[Path("a.png")],
                            image_labels=["one", "two"])


def test_authorize_requires_env_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    import urllib.request

    req = urllib.request.Request("https://example.invalid")
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        gemini_vlm._authorize(req)
