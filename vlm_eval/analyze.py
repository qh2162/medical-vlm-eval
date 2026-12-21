"""Score VLM answers against ground truth; write results/summary.json."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parent.parent


def harrell_c(times, events, scores) -> float:
    times, events, scores = map(np.asarray, (times, events, scores))
    num = den = 0.0
    for i in range(len(times)):
        if events[i] != 1:
            continue
        for j in range(len(times)):
            if times[j] > times[i]:
                den += 1
                num += 1.0 if scores[i] > scores[j] else 0.5 if scores[i] == scores[j] else 0.0
    return float(num / den) if den else float("nan")


def boot_ci(fn, n, reps=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        try:
            v = fn(idx)
        except Exception:
            continue
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < 50:
        return [float("nan"), float("nan")]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main() -> None:
    df = pd.read_csv(REPO / "results" / "eval_rows.csv")
    df = df[pd.to_numeric(df["vlm_max_axial_diameter_cm"], errors="coerce").notna()].copy()
    for c in ["vlm_max_axial_diameter_cm", "vlm_estimated_volume_cm3",
              "vlm_risk_percentile_0to100", "vlm_heterogeneity_1to5",
              "vlm_spiculation_1to5", "vlm_confidence_0to1"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["gt_diameter_cm"] = df["axial_diameter_mm"] / 10.0
    n = len(df)
    out: dict = {"n": int(n), "model": "gemini-3.5-flash-lite", "temperature": 0}

    def corr(a, b):
        x, y = df[a].to_numpy(float), df[b].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        return {
            "spearman": float(stats.spearmanr(x, y).statistic),
            "spearman_ci95": boot_ci(lambda i: stats.spearmanr(x[i], y[i]).statistic, len(x)),
            "pearson": float(np.corrcoef(x, y)[0, 1]),
            "n": int(len(x)),
        }

    # Diameter
    d = df["vlm_max_axial_diameter_cm"] - df["gt_diameter_cm"]
    out["diameter"] = {**corr("vlm_max_axial_diameter_cm", "gt_diameter_cm"),
                       "mae_cm": float(d.abs().mean()), "bias_cm": float(d.mean()),
                       "mape_pct": float((d.abs() / df["gt_diameter_cm"]).mean() * 100)}
    # Volume (log scale)
    df["log_vlm_vol"] = np.log10(df["vlm_estimated_volume_cm3"].clip(lower=0.1))
    df["log_gt_vol"] = np.log10(df["shape_volume_cm3"])
    dv = df["log_vlm_vol"] - df["log_gt_vol"]
    out["volume"] = {**corr("log_vlm_vol", "log_gt_vol"),
                     "median_ratio_vlm_over_gt": float((df["vlm_estimated_volume_cm3"] / df["shape_volume_cm3"]).median()),
                     "mean_log10_error": float(dv.mean()),
                     "frac_within_2x": float((dv.abs() <= np.log10(2)).mean())}
    # Image side accuracy
    out["image_side_accuracy"] = float((df["vlm_image_side"] == df["image_side"]).mean())
    # Heterogeneity vs measured intensity spread (proxy ground truth)
    out["heterogeneity_vs_fo_std"] = corr("vlm_heterogeneity_1to5", "fo_std")
    out["heterogeneity_vs_entropy"] = corr("vlm_heterogeneity_1to5", "fo_entropy")
    out["spiculation_vs_sphericity"] = corr("vlm_spiculation_1to5", "shape_sphericity_proxy")
    # Risk impression vs Cox percentile and vs survival
    out["risk_vs_cox_percentile"] = corr("vlm_risk_percentile_0to100", "cox_percentile")
    dr = df["vlm_risk_percentile_0to100"] - df["cox_percentile"]
    out["risk_percentile_mae"] = float(dr.abs().mean())
    out["risk_percentile_bias"] = float(dr.mean())
    t, e = df["Survival.time"].to_numpy(float), df["deadstatus.event"].to_numpy(float)
    for name, col in [("vlm_risk", "vlm_risk_percentile_0to100"),
                      ("cox_combined", "risk_clinical_plus_imaging"),
                      ("cox_clinical", "risk_clinical"),
                      ("tumor_volume", "shape_volume_cm3"),
                      ("vlm_diameter", "vlm_max_axial_diameter_cm")]:
        s = df[col].to_numpy(float)
        out[f"cindex_{name}"] = {
            "c": harrell_c(t, e, s),
            "ci95": boot_ci(lambda i, s=s: harrell_c(t[i], e[i], s[i]), n),
        }
    out["confidence_mean"] = float(df["vlm_confidence_0to1"].mean())
    out["confidence_vs_diameter_error"] = corr("vlm_confidence_0to1", "gt_diameter_cm")
    df["abs_diameter_error"] = d.abs()
    out["confidence_vs_abs_error"] = corr("vlm_confidence_0to1", "abs_diameter_error")
    # By volume quintile
    out["by_volume_quintile"] = (
        df.groupby("volume_quintile")
        .apply(lambda g: pd.Series({
            "n": len(g),
            "gt_volume_median_cm3": g["shape_volume_cm3"].median(),
            "vlm_volume_median_cm3": g["vlm_estimated_volume_cm3"].median(),
            "diameter_mae_cm": (g["vlm_max_axial_diameter_cm"] - g["gt_diameter_cm"]).abs().mean(),
            "risk_mae_percentile": (g["vlm_risk_percentile_0to100"] - g["cox_percentile"]).abs().mean(),
        }), include_groups=False)
        .round(3).to_dict(orient="index")
    )
    out["by_volume_quintile"] = {str(k): v for k, v in out["by_volume_quintile"].items()}
    path = REPO / "results" / "summary.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
