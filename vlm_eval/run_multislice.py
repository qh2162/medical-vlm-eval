"""Run the multi-slice VLM evaluation on the same 40 patients.

Input per patient: five axial slices at fixed offsets from the
largest-tumor-area slice (-30, -15, 0, +15, +30 mm; inferior to
superior), each rendered exactly like the single-slice condition
(soft-tissue window, red GTV contour where present, yellow 5 cm bar,
512x512 PNG) and sent as five labeled image parts in one Gemini call
(temperature 0, JSON mode). The structured questions are identical to
the single-slice prompt, with two wording changes forced by the input:
the diameter is asked on the center (largest-tumor) slice, so it scores
against the same ground truth, and the volume is estimated from the
stack instead of a single slice.

The patient list and ground truth come from results/eval_rows.csv (the
single-slice run), so the comparison is paired by construction.
Responses are cached in results/cache_multislice/<PatientID>.json;
rendered stack PNGs go to a work directory (not shipped) unless a
montage example is requested.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from .gemini_vlm import QuotaError, generate
from .render import (
    MULTISLICE_OFFSETS_MM,
    load_volume_and_mask,
    render_multislice,
    save_montage,
)

REPO = Path(__file__).resolve().parent.parent

PROMPT = """You are shown five axial chest CT slices (soft-tissue window) from one patient with non-small cell lung cancer, in order from inferior to superior. Slice 3 of 5 (the center slice) has the largest tumor area; slices 1, 2, 4, 5 are 30 mm below, 15 mm below, 15 mm above, and 30 mm above it. The red contour outlines the gross tumor where it is present on a slice; a slice may show no contour if the tumor does not extend that far. A yellow bar at bottom left of each slice is 5 cm.

Answer with JSON only, exactly these fields:
{
  "tumor_visible": true/false,
  "image_side": "left_half" | "right_half" | "center",
  "location_description": "short phrase",
  "max_axial_diameter_cm": number (estimate the tumor's largest diameter on the center slice, slice 3, using the 5 cm bar),
  "estimated_volume_cm3": number (estimate total 3D tumor volume from this five-slice stack),
  "heterogeneity_1to5": integer 1 (homogeneous) to 5 (very heterogeneous),
  "necrosis_suspected": true/false,
  "spiculation_1to5": integer 1 (smooth) to 5 (very spiculated/irregular margin),
  "risk_percentile_0to100": number (your impression of this patient's mortality risk percentile relative to a typical NSCLC radiotherapy cohort; 50 = average, 90 = much higher risk than average),
  "confidence_0to1": number,
  "rationale": "one or two sentences"
}
Do not use any information beyond these images. Give numbers, not ranges."""

_LABELS = [
    "Slice 1 of 5: 30 mm inferior to the largest-tumor slice.",
    "Slice 2 of 5: 15 mm inferior to the largest-tumor slice.",
    "Slice 3 of 5: largest-tumor slice (center).",
    "Slice 4 of 5: 15 mm superior to the largest-tumor slice.",
    "Slice 5 of 5: 30 mm superior to the largest-tumor slice.",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/nsclc-radiomics",
                    help="NSCLC-Radiomics root (see data/README.md for layout)")
    ap.add_argument("--limit", type=int, default=0,
                    help="only first N patients of the single-slice sample (pilot)")
    ap.add_argument("--patients", default="",
                    help="comma-separated PatientIDs to run (default: all 40)")
    ap.add_argument("--sleep", type=float, default=6.0,
                    help="seconds between API calls")
    ap.add_argument("--work-dir", default=str(REPO / "results" / "multislice_work"),
                    help="where rendered stack PNGs are written")
    ap.add_argument("--montage-patients", default="",
                    help="comma-separated PatientIDs to also save as example "
                         "montages under examples/multislice/")
    args = ap.parse_args()

    root = Path(args.data_root)
    series_csv = root / "output" / "series_list.csv"
    dicom_dir = root / "data" / "dicom"
    sample = pd.read_csv(REPO / "results" / "eval_rows.csv")
    if args.patients:
        wanted = [p.strip() for p in args.patients.split(",") if p.strip()]
        sample = sample[sample["PatientID"].isin(wanted)]
    if args.limit:
        sample = sample.iloc[: args.limit]
    montage = {p.strip() for p in args.montage_patients.split(",") if p.strip()}

    cache_dir = REPO / "results" / "cache_multislice"
    cache_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    done = 0
    for _, r in sample.iterrows():
        pid = r["PatientID"]
        cache = cache_dir / f"{pid}.json"
        montage_png = REPO / "examples" / "multislice" / f"{pid}_stack.png"
        if cache.exists() and (pid not in montage or montage_png.exists()):
            print(f"{pid}: cached")
            done += 1
            continue
        vol, mask, ps, dz = load_volume_and_mask(dicom_dir, series_csv, pid)
        stack = render_multislice(vol, mask, ps, dz, work_dir, pid)
        pngs = [Path(s["png"]) for s in stack]
        if pid in montage:
            save_montage(pngs, montage_png)
        if cache.exists():
            print(f"{pid}: cached (montage rendered)")
            done += 1
            continue
        try:
            text = generate(PROMPT, image_pngs=pngs, image_labels=_LABELS)
        except QuotaError as e:
            print(f"{pid}: QUOTA STOP - {e}")
            break
        try:
            answer = json.loads(text)
        except json.JSONDecodeError:
            answer = {"_parse_error": text[:500]}
        # Ship no local paths: keep slice geometry, drop png locations.
        stack_gt = [{k: v for k, v in s.items() if k != "png"} for s in stack]
        rec = {
            "PatientID": pid,
            "condition": "multislice_5x15mm",
            "offsets_mm": list(MULTISLICE_OFFSETS_MM),
            "slice_spacing_mm": dz,
            "stack_gt": stack_gt,
            "vlm": answer,
        }
        cache.write_text(json.dumps(rec, indent=2))
        done += 1
        print(f"{pid}: vol={r['shape_volume_cm3']:.1f}cm3 "
              f"vlm_diam={answer.get('max_axial_diameter_cm')} "
              f"vlm_vol={answer.get('estimated_volume_cm3')} "
              f"vlm_risk={answer.get('risk_percentile_0to100')}")
        time.sleep(args.sleep)
    print(f"multislice responses available: {done}/{len(sample)}")


if __name__ == "__main__":
    main()
