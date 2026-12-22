"""Paired single-slice vs multi-slice comparison.

Reads the single-slice rows (results/eval_rows.csv) and the cached
multi-slice responses (results/cache_multislice/), restricts to patients
with both answers, and writes:

- results/multislice_rows.csv    one row per patient, ground truth plus
                                 single_*/multi_* answers and errors
- results/multislice_summary.json per-condition metrics and paired
                                 differences (bootstrap CIs, Wilcoxon
                                 signed-rank, exact McNemar)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .analyze import boot_ci, harrell_c

REPO = Path(__file__).resolve().parent.parent

GT_COLS = ["PatientID", "shape_volume_cm3", "axial_diameter_mm", "image_side",
           "cox_percentile", "risk_clinical_plus_imaging", "Survival.time",
           "deadstatus.event", "volume_quintile", "fo_std", "fo_entropy",
           "shape_sphericity_proxy", "shape_extent_slice_mm"]
ANSWER_FIELDS = ["tumor_visible", "image_side", "location_description",
                 "max_axial_diameter_cm", "estimated_volume_cm3",
                 "heterogeneity_1to5", "necrosis_suspected", "spiculation_1to5",
                 "risk_percentile_0to100", "confidence_0to1", "rationale"]


def load_rows() -> pd.DataFrame:
    """Paired single/multi-slice rows for patients with both answers cached."""
    single = pd.read_csv(REPO / "results" / "eval_rows.csv")
    rows = []
    for _, r in single.iterrows():
        cache = REPO / "results" / "cache_multislice" / f"{r['PatientID']}.json"
        if not cache.exists():
            continue
        rec = json.loads(cache.read_text())
        if "_parse_error" in rec["vlm"]:
            continue
        row = {c: r[c] for c in GT_COLS}
        for f in ANSWER_FIELDS:
            row[f"single_{f}"] = r.get(f"vlm_{f}")
            row[f"multi_{f}"] = rec["vlm"].get(f)
        stack = rec["stack_gt"]
        row["stack_slices_with_tumor"] = int(
            sum(s["slice_tumor_pixels"] > 0 for s in stack))
        row["stack_center_slice_index"] = stack[2]["slice_index"]
        row["single_slice_index"] = int(r["slice_index"])
        rows.append(row)
    df = pd.DataFrame(rows)
    for cond in ("single", "multi"):
        for f in ("max_axial_diameter_cm", "estimated_volume_cm3",
                  "heterogeneity_1to5", "spiculation_1to5",
                  "risk_percentile_0to100", "confidence_0to1"):
            df[f"{cond}_{f}"] = pd.to_numeric(df[f"{cond}_{f}"], errors="coerce")
    df["gt_diameter_cm"] = df["axial_diameter_mm"] / 10.0
    return df


def _spearman(x, y) -> float:
    """Spearman rank correlation over finite pairs; NaN if fewer than 3."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return float("nan")
    return float(stats.spearmanr(x[ok], y[ok]).statistic)


def condition_metrics(df: pd.DataFrame, cond: str) -> dict:
    """All per-condition metrics for ``cond`` in {"single", "multi"}."""
    n = len(df)
    d_err = df[f"{cond}_max_axial_diameter_cm"] - df["gt_diameter_cm"]
    log_err = (np.log10(df[f"{cond}_estimated_volume_cm3"].clip(lower=0.1))
               - np.log10(df["shape_volume_cm3"]))
    risk_err = df[f"{cond}_risk_percentile_0to100"] - df["cox_percentile"]
    t, e = df["Survival.time"].to_numpy(float), df["deadstatus.event"].to_numpy(float)
    risk = df[f"{cond}_risk_percentile_0to100"].to_numpy(float)
    return {
        "diameter": {
            "spearman": _spearman(df[f"{cond}_max_axial_diameter_cm"], df["gt_diameter_cm"]),
            "spearman_ci95": boot_ci(
                lambda i: _spearman(df[f"{cond}_max_axial_diameter_cm"].to_numpy()[i],
                                    df["gt_diameter_cm"].to_numpy()[i]), n),
            "mae_cm": float(d_err.abs().mean()),
            "bias_cm": float(d_err.mean()),
            "mape_pct": float((d_err.abs() / df["gt_diameter_cm"]).mean() * 100),
            "frac_underestimated": float((d_err < 0).mean()),
        },
        "volume": {
            "spearman_log": _spearman(np.log10(df[f"{cond}_estimated_volume_cm3"].clip(lower=0.1)),
                                      np.log10(df["shape_volume_cm3"])),
            "spearman_ci95": boot_ci(
                lambda i: _spearman(
                    np.log10(df[f"{cond}_estimated_volume_cm3"].clip(lower=0.1).to_numpy()[i]),
                                    np.log10(df["shape_volume_cm3"].to_numpy()[i])), n),
            "median_ratio_vlm_over_gt": float(
                (df[f"{cond}_estimated_volume_cm3"] / df["shape_volume_cm3"]).median()),
            "mean_log10_error": float(log_err.mean()),
            "mae_log10": float(log_err.abs().mean()),
            "frac_within_2x": float((log_err.abs() <= np.log10(2)).mean()),
            "frac_underestimated": float((log_err < 0).mean()),
        },
        "image_side_accuracy": float((df[f"{cond}_image_side"] == df["image_side"]).mean()),
        "image_side_counts": df[f"{cond}_image_side"].value_counts().to_dict(),
        # Diagnostic only: accuracy if left/right answers are read as
        # anatomical side (radiological convention flips image side).
        "image_side_accuracy_if_anatomical": float((
            df[f"{cond}_image_side"].map(
                {"left_half": "right_half", "right_half": "left_half",
                 "center": "center"}) == df["image_side"]).mean()),
        "heterogeneity_vs_fo_std_spearman": _spearman(
            df[f"{cond}_heterogeneity_1to5"], df["fo_std"]),
        "heterogeneity_vs_entropy_spearman": _spearman(
            df[f"{cond}_heterogeneity_1to5"], df["fo_entropy"]),
        "spiculation_vs_sphericity_spearman": _spearman(df[f"{cond}_spiculation_1to5"],
                                                        df["shape_sphericity_proxy"]),
        "risk": {
            "spearman_vs_cox_percentile": _spearman(df[f"{cond}_risk_percentile_0to100"],
                                                    df["cox_percentile"]),
            "spearman_ci95": boot_ci(
                lambda i: _spearman(df[f"{cond}_risk_percentile_0to100"].to_numpy()[i],
                                    df["cox_percentile"].to_numpy()[i]), n),
            "mae_percentile_points": float(risk_err.abs().mean()),
            "bias_percentile_points": float(risk_err.mean()),
            "range": [float(df[f"{cond}_risk_percentile_0to100"].min()),
                      float(df[f"{cond}_risk_percentile_0to100"].max())],
            "cindex": harrell_c(t, e, risk),
            "cindex_ci95": boot_ci(lambda i: harrell_c(t[i], e[i], risk[i]), n),
        },
        "confidence_mean": float(df[f"{cond}_confidence_0to1"].mean()),
        "confidence_vs_abs_diameter_error_spearman": _spearman(
            df[f"{cond}_confidence_0to1"], d_err.abs()),
        "confidence_vs_abs_log_volume_error_spearman": _spearman(
            df[f"{cond}_confidence_0to1"], log_err.abs()),
    }


def _paired(df: pd.DataFrame, single_err: pd.Series, multi_err: pd.Series) -> dict:
    """Paired comparison of absolute errors (multi minus single)."""
    s, m = single_err.to_numpy(float), multi_err.to_numpy(float)
    diff = m - s
    out = {
        "mean_abs_error_single": float(s.mean()),
        "mean_abs_error_multi": float(m.mean()),
        "mean_diff_multi_minus_single": float(diff.mean()),
        "mean_diff_ci95": boot_ci(lambda i: float(diff[i].mean()), len(diff)),
        "median_diff_multi_minus_single": float(np.median(diff)),
        "frac_patients_multi_better": float((diff < 0).mean()),
        "frac_patients_multi_worse": float((diff > 0).mean()),
    }
    if np.any(diff != 0):
        w = stats.wilcoxon(s, m)
        out["wilcoxon_statistic"] = float(w.statistic)
        out["wilcoxon_p"] = float(w.pvalue)
    return out


def _mcnemar(single_ok: pd.Series, multi_ok: pd.Series) -> dict:
    """Exact McNemar test on paired correct/incorrect outcomes."""
    b = int((single_ok & ~multi_ok).sum())   # single right, multi wrong
    c = int((~single_ok & multi_ok).sum())   # single wrong, multi right
    p = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0
    return {"single_only_correct": b, "multi_only_correct": c, "mcnemar_exact_p": p}


def main() -> None:
    df = load_rows()
    if df.empty:
        raise SystemExit("no multi-slice responses cached yet")
    n = len(df)
    # Per-patient error columns for the shipped CSV.
    for cond in ("single", "multi"):
        df[f"{cond}_diameter_error_cm"] = df[f"{cond}_max_axial_diameter_cm"] - df["gt_diameter_cm"]
        df[f"{cond}_volume_ratio"] = df[f"{cond}_estimated_volume_cm3"] / df["shape_volume_cm3"]
        df[f"{cond}_log10_volume_error"] = np.log10(df[f"{cond}_volume_ratio"].clip(lower=1e-6))
        df[f"{cond}_risk_error_points"] = (
            df[f"{cond}_risk_percentile_0to100"] - df["cox_percentile"])
        df[f"{cond}_image_side_correct"] = df[f"{cond}_image_side"] == df["image_side"]
    df.to_csv(REPO / "results" / "multislice_rows.csv", index=False)

    out = {
        "n_paired": int(n),
        "model": "gemini-3.5-flash-lite",
        "temperature": 0,
        "multislice_design": "5 slices at -30/-15/0/+15/+30 mm from the "
                             "largest-tumor-area slice, labeled image parts, "
                             "same structured questions as single-slice",
        "stack_slices_with_tumor_counts": {
            str(k): int(v) for k, v in
            df["stack_slices_with_tumor"].value_counts().sort_index().items()},
        "center_slice_matches_single_slice_frac": float(
            (df["stack_center_slice_index"] == df["single_slice_index"]).mean()),
        "single": condition_metrics(df, "single"),
        "multi": condition_metrics(df, "multi"),
        "by_volume_quintile": {
            str(q): {
                "n": float(len(g)),
                "gt_volume_median_cm3": round(float(g["shape_volume_cm3"].median()), 3),
                "single_volume_median_cm3": round(
                    float(g["single_estimated_volume_cm3"].median()), 3),
                "multi_volume_median_cm3": round(
                    float(g["multi_estimated_volume_cm3"].median()), 3),
                "single_median_ratio": round(float(g["single_volume_ratio"].median()), 3),
                "multi_median_ratio": round(float(g["multi_volume_ratio"].median()), 3),
                "single_diameter_mae_cm": round(
                    float(g["single_diameter_error_cm"].abs().mean()), 3),
                "multi_diameter_mae_cm": round(
                    float(g["multi_diameter_error_cm"].abs().mean()), 3),
                "stack_slices_with_tumor_median": round(
                    float(g["stack_slices_with_tumor"].median()), 3),
            }
            for q, g in df.groupby("volume_quintile")},
        "paired": {
            "diameter_abs_error_cm": _paired(
                df, df["single_diameter_error_cm"].abs(), df["multi_diameter_error_cm"].abs()),
            "volume_abs_log10_error": _paired(
                df, df["single_log10_volume_error"].abs(), df["multi_log10_volume_error"].abs()),
            "risk_abs_error_points": _paired(
                df, df["single_risk_error_points"].abs(), df["multi_risk_error_points"].abs()),
            "image_side_correct": _mcnemar(df["single_image_side_correct"],
                                           df["multi_image_side_correct"]),
            "volume_within_2x": _mcnemar(
                df["single_log10_volume_error"].abs() <= np.log10(2),
                df["multi_log10_volume_error"].abs() <= np.log10(2)),
            "delta_spearman_volume_log": {
                "delta": _spearman(np.log10(df["multi_estimated_volume_cm3"].clip(lower=0.1)),
                                   np.log10(df["shape_volume_cm3"]))
                         - _spearman(np.log10(df["single_estimated_volume_cm3"].clip(lower=0.1)),
                                     np.log10(df["shape_volume_cm3"])),
                "ci95": boot_ci(lambda i: _spearman(
                    np.log10(df["multi_estimated_volume_cm3"].clip(lower=0.1).to_numpy()[i]),
                    np.log10(df["shape_volume_cm3"].to_numpy()[i]))
                    - _spearman(
                        np.log10(df["single_estimated_volume_cm3"].clip(lower=0.1).to_numpy()[i]),
                                np.log10(df["shape_volume_cm3"].to_numpy()[i])), n),
            },
            "delta_spearman_risk": {
                "delta": _spearman(df["multi_risk_percentile_0to100"], df["cox_percentile"])
                         - _spearman(df["single_risk_percentile_0to100"], df["cox_percentile"]),
                "ci95": boot_ci(lambda i: _spearman(
                    df["multi_risk_percentile_0to100"].to_numpy()[i],
                                                   df["cox_percentile"].to_numpy()[i])
                                - _spearman(df["single_risk_percentile_0to100"].to_numpy()[i],
                                            df["cox_percentile"].to_numpy()[i]), n),
            },
        },
    }
    path = REPO / "results" / "multislice_summary.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
