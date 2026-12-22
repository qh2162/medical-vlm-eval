#!/usr/bin/env python3
"""Reproduce the headline results from cached responses — no API key needed.

Re-runs the three analyses (single-slice, paired multi-slice, faithfulness
audit) on the committed cached model responses in ``results/``, then checks
every regenerated summary number against the previously committed summary.
Exits non-zero if any value differs by more than a small float tolerance
(bootstrap CIs are seeded, so differences should be at most numerical noise
across library versions).

Usage:
    python scripts/reproduce.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

SUMMARIES = ["summary.json", "multislice_summary.json", "faithfulness.json"]
TOL = 1e-4


def flatten(obj, prefix: str = "") -> dict[str, float]:
    """Flatten nested dicts/lists to {dotted.path: numeric value}."""
    out: dict[str, float] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}[{i}]"))
    elif isinstance(obj, int | float) and not isinstance(obj, bool):
        out[prefix] = float(obj)
    return out


def compare(name: str, before: dict, after: dict) -> list[str]:
    """Return mismatch descriptions between two summary dicts."""
    a, b = flatten(before), flatten(after)
    problems = []
    for key in sorted(set(a) | set(b)):
        if key not in a or key not in b:
            problems.append(f"{name}: {key} present in only one version")
        elif math.isnan(a[key]) and math.isnan(b[key]):
            continue
        elif abs(a[key] - b[key]) > TOL + TOL * abs(a[key]):
            problems.append(f"{name}: {key} committed={a[key]} regenerated={b[key]}")
    return problems


def main() -> int:
    results = REPO / "results"
    committed = {name: json.loads((results / name).read_text()) for name in SUMMARIES}

    # The faithfulness audit must run purely from cache; refuse to make
    # API calls from a reproduction run.
    import pandas as pd

    from vlm_eval import analyze, analyze_multislice, faithfulness

    rows = pd.read_csv(results / "eval_rows.csv")
    picks = rows.iloc[:: max(1, len(rows) // 6)][:6]["PatientID"]
    missing = [pid for pid in picks
               if not (results / "cache_faithfulness" / f"{pid}.json").exists()]
    if missing:
        print(f"FAIL: faithfulness cache missing for {missing}; "
              "refusing to call the API during reproduction.")
        return 1

    print("== single-slice analysis (results/eval_rows.csv) ==")
    analyze.main()
    print("== paired multi-slice analysis (results/cache_multislice/) ==")
    analyze_multislice.main()
    print("== faithfulness audit (results/cache_faithfulness/) ==")
    faithfulness.main()

    problems: list[str] = []
    for name in SUMMARIES:
        regenerated = json.loads((results / name).read_text())
        problems += compare(name, committed[name], regenerated)

    if problems:
        print(f"\nFAIL: {len(problems)} value(s) differ from the committed summaries:")
        for p in problems[:20]:
            print(" ", p)
        return 1
    print("\nPASS: regenerated summaries match the committed results "
          f"(tolerance {TOL:g}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
