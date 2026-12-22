"""Faithfulness audit (Option B): VLM report from structured features.

For a few sampled patients, give Gemini the structured feature/clinical
table (no image) and ask for a short prognostic report. Then extract
every number in the report and check it against the source values
(with tolerance for rounding/percentile restatement). Numbers with no
source match are flagged as unsupported. Cached; ~6 API calls total.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd

from .gemini_vlm import QuotaError, generate

REPO = Path(__file__).resolve().parent.parent
FIELDS = ["age", "gender", "Overall.Stage", "Histology", "shape_volume_cm3",
          "shape_max_diameter_mm", "fo_mean", "fo_std", "fo_entropy",
          "cox_percentile", "clinical_percentile"]


def audit_numbers(report: str, source: dict) -> dict:
    """Check every number in ``report`` against the ``source`` values.

    A number counts as supported when it matches a source value within
    rounding tolerance (max of 0.6 absolute or 3% relative), with the
    tumor diameter also allowed in cm. Returns counts plus the list of
    unsupported numbers.
    """
    cleaned = re.sub(r"cm[³3]|mm[³3]", "cm", report)
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", cleaned)]
    src_vals = [float(v) for v in source.values()
                if isinstance(v, int | float) and pd.notna(v)]
    # also allow diameter in cm and volume rounded variants
    src_vals += [source.get("shape_max_diameter_mm", 0) / 10.0]
    supported, unsupported = [], []
    for x in nums:
        ok = any(abs(x - s) <= max(0.6, 0.03 * abs(s)) for s in src_vals)
        (supported if ok else unsupported).append(x)
    return {"n_numbers": len(nums), "n_supported": len(supported),
            "unsupported": unsupported}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--sleep", type=float, default=6.0)
    args = ap.parse_args()
    df = pd.read_csv(REPO / "results" / "eval_rows.csv")
    picks = df.iloc[:: max(1, len(df) // args.n)][: args.n]
    cache_dir = REPO / "results" / "cache_faithfulness"
    cache_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for _, r in picks.iterrows():
        pid = r["PatientID"]
        cache = cache_dir / f"{pid}.json"
        source = {}
        for k in FIELDS:
            try:
                source[k] = float(r[k])
            except (TypeError, ValueError):
                source[k] = str(r[k])
        if cache.exists():
            rec = json.loads(cache.read_text())
        else:
            prompt = (
                "Write a short structured prognostic report (150-200 words, English) "
                "for this NSCLC patient using ONLY the data below. Do not invent "
                "values, dates, treatments, or findings not present.\n\n"
                + json.dumps(source, indent=2)
                + "\n\nNote: cox_percentile is the patient's mortality-risk percentile "
                  "from a trained Cox model (clinical+imaging); clinical_percentile "
                  "is from clinical variables only.")
            try:
                report = generate(prompt, json_mode=False)
            except QuotaError as e:
                print(f"{pid}: QUOTA STOP {e}")
                break
            rec = {"PatientID": pid, "source": source, "report": report,
                   "audit": audit_numbers(report, source)}
            cache.write_text(json.dumps(rec, indent=2))
            time.sleep(args.sleep)
        results.append(rec)
        print(pid, rec["audit"])
    if results:
        tot = sum(r["audit"]["n_numbers"] for r in results)
        sup = sum(r["audit"]["n_supported"] for r in results)
        summary = {"n_reports": len(results), "total_numbers": tot,
                   "supported_numbers": sup,
                   "unsupported_rate": 1 - sup / tot if tot else None,
                   "reports": results}
        (REPO / "results" / "faithfulness.json").write_text(json.dumps(summary, indent=2))
        print(f"unsupported rate: {summary['unsupported_rate']:.3f} ({tot-sup}/{tot})")


if __name__ == "__main__":
    main()
