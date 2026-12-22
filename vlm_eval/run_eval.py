"""Run the VLM evaluation: sample -> render -> query -> cache.

Sample: 40 patients stratified by tumor-volume quintile (8 per quintile,
seed 42) from the 422-case NSCLC-Radiomics cohort. One Gemini call per
patient (temperature 0, JSON mode); responses cached in
results/cache/<PatientID>.json so re-runs cost no quota.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .gemini_vlm import QuotaError, generate
from .render import load_volume_and_mask, render_slice

REPO = Path(__file__).resolve().parent.parent
PROMPT = """You are shown one axial chest CT slice (soft-tissue window) from a patient with non-small cell lung cancer. The red contour outlines the gross tumor on this slice (the slice with the largest tumor area). A yellow bar at bottom left is 5 cm.

Answer with JSON only, exactly these fields:
{
  "tumor_visible": true/false,
  "image_side": "left_half" | "right_half" | "center",
  "location_description": "short phrase",
  "max_axial_diameter_cm": number (estimate the tumor's largest diameter on this slice, using the 5 cm bar),
  "estimated_volume_cm3": number (estimate total 3D tumor volume from this single slice),
  "heterogeneity_1to5": integer 1 (homogeneous) to 5 (very heterogeneous),
  "necrosis_suspected": true/false,
  "spiculation_1to5": integer 1 (smooth) to 5 (very spiculated/irregular margin),
  "risk_percentile_0to100": number (your impression of this patient's mortality risk percentile relative to a typical NSCLC radiotherapy cohort; 50 = average, 90 = much higher risk than average),
  "confidence_0to1": number,
  "rationale": "one or two sentences"
}
Do not use any information beyond this image. Give numbers, not ranges."""


def select_sample(features_csv: Path, risk_csv: Path, n_per_quintile: int = 8,
                  seed: int = 42) -> pd.DataFrame:
    """Stratified sample: ``n_per_quintile`` patients per tumor-volume quintile.

    Deterministic for a fixed ``seed`` (42 for the committed sample).
    Adds Cox risk percentiles (rank within the full cohort) and the
    volume-quintile label used for stratification.
    """
    df = pd.read_csv(features_csv)
    risk = pd.read_csv(risk_csv)
    df = df.merge(risk, on="PatientID", how="left")
    df["cox_percentile"] = df["risk_clinical_plus_imaging"].rank(pct=True) * 100
    df["clinical_percentile"] = df["risk_clinical"].rank(pct=True) * 100
    df["volume_quintile"] = pd.qcut(df["shape_volume_cm3"], 5, labels=False)
    rng = np.random.default_rng(seed)
    picks = []
    for _q, grp in df.groupby("volume_quintile"):
        idx = rng.choice(grp.index.to_numpy(), size=n_per_quintile, replace=False)
        picks.append(df.loc[idx])
    sample = pd.concat(picks).sort_values("shape_volume_cm3").reset_index(drop=True)
    return sample


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/nsclc-radiomics",
                    help="NSCLC-Radiomics root (see data/README.md for layout)")
    ap.add_argument("--risk-csv", default="data/cohort_risk_scores.csv",
                    help="per-patient Cox risk scores from oncology-agent")
    ap.add_argument("--n-per-quintile", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only first N sampled patients (pilot)")
    ap.add_argument("--sleep", type=float, default=6.0, help="seconds between API calls")
    args = ap.parse_args()
    root = Path(args.data_root)
    features_csv = root / "output" / "features_merged_clinical.csv"
    series_csv = root / "output" / "series_list.csv"
    dicom_dir = root / "data" / "dicom"

    sample = select_sample(features_csv, Path(args.risk_csv), args.n_per_quintile)
    if args.limit:
        sample = sample.iloc[: args.limit]
    cache_dir = REPO / "results" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, r in sample.iterrows():
        pid = r["PatientID"]
        cache = cache_dir / f"{pid}.json"
        png = REPO / "examples" / "slices" / f"{pid}.png"
        if cache.exists():
            rec = json.loads(cache.read_text())
            print(f"{pid}: cached")
        else:
            vol, mask, ps, dz = load_volume_and_mask(dicom_dir, series_csv, pid)
            gt_slice = render_slice(vol, mask, ps, png)
            # Ship no local paths: store the repo-relative PNG location.
            gt_slice["png"] = str(png.relative_to(REPO))
            try:
                text = generate(PROMPT, image_png=png)
            except QuotaError as e:
                print(f"{pid}: QUOTA STOP - {e}")
                break
            try:
                answer = json.loads(text)
            except json.JSONDecodeError:
                answer = {"_parse_error": text[:500]}
            rec = {"PatientID": pid, "slice_gt": gt_slice, "vlm": answer}
            cache.write_text(json.dumps(rec, indent=2))
            print(f"{pid}: vol={r['shape_volume_cm3']:.1f}cm3 "
                  f"vlm_diam={answer.get('max_axial_diameter_cm')} "
                  f"vlm_risk={answer.get('risk_percentile_0to100')}")
            time.sleep(args.sleep)
        rows.append({**{k: r[k] for k in sample.columns}, **rec["slice_gt"],
                     **{f"vlm_{k}": v for k, v in rec["vlm"].items()}})
    out = pd.DataFrame(rows)
    out_path = REPO / "results" / "eval_rows.csv"
    out.to_csv(out_path, index=False)
    print(f"wrote {out_path} rows={len(out)}")


if __name__ == "__main__":
    main()
