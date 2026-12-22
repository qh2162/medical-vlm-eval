# Medical VLM Evaluation: Where Vision-Language Intuition Fails

[![CI](https://github.com/qh2162/medical-vlm-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/qh2162/medical-vlm-eval/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

Author: Qiao Huang (qh2162)

## Contents

- [Installation](#installation)
- [Quickstart](#quickstart)
- [Methods](#methods)
- [Results (n = 40)](#results-n--40)
- [Limitations](#limitations)
- [Data availability, ethics, and intended use](#data-availability-ethics-and-intended-use)
- [Reproduce](#reproduce)
- [Repository layout](#repository-layout)
- [Related projects](#related-projects)
- [Citation](#citation)
- [License](#license)

## Installation

Requires Python 3.11 or 3.12 (3.10 also works; CI tests 3.11 and 3.12).

```bash
git clone https://github.com/qh2162/medical-vlm-eval.git
cd medical-vlm-eval
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # pinned runtime environment
pip install -r requirements-dev.txt    # optional: pytest + ruff
```

`pip install -e .` also works if you prefer installing the `vlm_eval`
package (compatible version ranges are in `pyproject.toml`).

## Quickstart

Reproduce every headline number from the committed cached model
responses — no API key, no DICOM data, about a minute:

```bash
python scripts/reproduce.py
```

This re-runs the single-slice, paired multi-slice, and faithfulness
analyses and verifies the regenerated summaries against the committed
ones in `results/`. To run the tests instead:

```bash
pytest -q                  # unit + smoke tests, no network
python tests/test_smoke.py
```

Querying the model on new patients additionally needs the public
TCIA data and a Gemini API key; see [Reproduce](#reproduce) and
[`data/README.md`](data/README.md).

Companion to [oncology-agent](https://github.com/qh2162/oncology-agent).
That project showed a trained Cox model beats LLM intuition
for prognostic risk. This repo quantifies that claim directly: a
general-purpose vision-language model (Gemini 3.5 Flash-Lite) reads a
single tumor-centered CT slice per patient and answers structured
questions; every answer is scored against measured ground truth
(segmented tumor volume/diameter), the trained Cox model's risk
percentile, and actual survival. A paired follow-up then repeats the
same questions with a five-slice stack per patient, to test whether
more image input fixes the failures.

**Headline: the VLM ranks tumor size well but misjudges absolute size,
texture, location, and risk calibration — with high stated confidence.
Giving it five slices instead of one improves volume ranking
(ρ 0.85 → 0.92) but not calibration (median estimate still ~half the
true volume), and diameter, laterality, and risk impression get worse,
while stated confidence rises. It is a good interface and a poor
measurement instrument. Trained models should compute; VLMs should
communicate.**

## Methods

```mermaid
flowchart LR
    A[TCIA NSCLC-Radiomics<br/>422 CT + RTSTRUCT] --> B[Stratified sample<br/>40 patients, volume quintiles]
    B --> C[Render largest-tumor<br/>axial slice, contour + 5 cm bar]
    C --> D[Gemini VLM<br/>structured JSON, temp 0]
    C --> G[5-slice stack, ±30 mm<br/>same questions, paired]
    G --> D
    D --> E[Score vs ground truth<br/>volume / diameter / Cox / survival]
    B --> F[Faithfulness audit<br/>report from structured features]
```

- Sample: 40 patients, 8 per tumor-volume quintile (seed 42), volumes
  3.2–462 cm³. One API call per patient, temperature 0, JSON mode,
  responses cached (`results/cache/`).
- Image: axial slice with largest tumor area, soft-tissue window
  (WL 40 / WW 400), red GTV contour, yellow 5 cm scale bar, 512×512 PNG
  (`examples/slices/`).
- Questions: tumor visibility, image side, max axial diameter (cm),
  estimated 3D volume (cm³), heterogeneity 1–5, necrosis, spiculation
  1–5, mortality-risk percentile impression, confidence, rationale.
- Ground truth: segmented volume and axial Feret diameter from the
  RTSTRUCT mask; Cox clinical+imaging risk percentile from oncology-agent
  (internal CV C-index 0.608); observed survival.
- Multi-slice condition: the same 40 patients, five axial slices at
  fixed offsets from the largest-tumor slice (−30, −15, 0, +15, +30 mm,
  inferior to superior), each rendered identically (contour where
  present, 5 cm bar) and sent as five labeled image parts in one call.
  Identical structured questions; the diameter is asked on the center
  slice (same ground truth as single-slice) and the volume from the
  stack. Responses cached (`results/cache_multislice/`). Tumor was
  present on 1–5 of the 5 slices (median 4; all five in 11/40, i.e.
  tumor reaching both outer slices). Example stacks:
  `examples/multislice_cases.md`.
- Faithfulness audit: for 6 patients, the VLM writes a prognostic
  report from the structured feature table only; every number in the
  report is checked against source values.

![Axial chest CT slice (soft-tissue window) for patient LUNG1-362 with the gross tumor outlined by a red contour and a yellow 5 cm scale bar at bottom left](examples/slices/LUNG1-362.png)

*Figure 1 — Example model input (single-slice condition, patient
LUNG1-362): largest-tumor axial slice, red GTV contour, yellow 5 cm
scale bar. Ground truth volume 56.7 cm³, axial diameter 7.5 cm; the VLM
estimated 35.0 cm³ and 4.2 cm. More cases:
[`examples/example_cases.md`](examples/example_cases.md) and
[`examples/multislice_cases.md`](examples/multislice_cases.md).*

## Results (n = 40)

### Size: good ranking, systematic underestimation

| Quantity | Spearman ρ (95% CI) | Error |
|---|---|---|
| Axial diameter | 0.61 (0.31–0.84) | MAE 2.6 cm, bias −2.6 cm, MAPE 30% |
| Tumor volume (log) | 0.85 (0.69–0.92) | median VLM/GT ratio 0.54, only 58% within 2× |

Every diameter estimate was below the measured Feret diameter: the VLM
sizes the dominant mass, not the full contoured extent. Volume error
grows with tumor size (median estimate 90 cm³ in the top quintile vs
243 cm³ measured) — a compression toward "typical" values.

### Texture and location: near chance

| Judgment | Result |
|---|---|
| Heterogeneity vs measured intensity SD | ρ = −0.05 |
| Heterogeneity vs entropy | ρ = −0.14 |
| Spiculation vs sphericity | ρ = −0.14 |
| Image side (left/right/center) | 40% accuracy; 30/40 answered "left_half" |

The VLM's texture vocabulary does not track measured radiomics, and it
answers laterality with a strong left bias (plausibly mixing anatomical
and image coordinates despite explicit prompting).

### Risk impression: correlated, compressed, miscalibrated

- VLM risk percentile vs Cox percentile: ρ = 0.64 (0.35–0.83),
  MAE 19.5 percentile points, bias +8.4.
- All 40 impressions fell in 40–75: the VLM never uses the tails,
  exactly where prognostic stratification matters.
- Survival discrimination in this 40-patient sample (wide CIs):
  VLM risk C-index 0.52 (0.41–0.64); Cox combined 0.54 (0.43–0.66);
  measured volume alone 0.56; VLM diameter 0.58. Small-sample C-indices
  are noisy — the point is the VLM adds nothing over simple measured
  quantities, consistent with oncology-agent's full-cohort result
  (clinical 0.554 → clinical+imaging 0.608).
- Mean stated confidence 0.92, uncorrelated with actual error
  (ρ = −0.11): confidence is decorative.

### Multi-slice follow-up: better ranking, same calibration, worse elsewhere

Paired comparison on the same 40 patients (single slice vs five-slice
stack). Paired differences are multi minus single; CIs are paired
bootstrap, p-values Wilcoxon signed-rank (absolute errors) or exact
McNemar (correct/incorrect).

| Quantity | Single slice | Five slices | Paired difference |
|---|---|---|---|
| Volume ranking, Spearman ρ (log) | 0.85 (0.69–0.92) | 0.92 (0.82–0.96) | Δρ +0.07 (−0.01 to +0.18) |
| Volume median VLM/GT ratio | 0.54 | 0.52 | — |
| Volume within 2× of GT | 58% | 48% | McNemar p = 0.29 |
| Volume MAE, log10 | 0.32 | 0.29 | −0.031 (−0.109 to +0.027), p = 0.75 |
| Diameter ρ / MAE | 0.61 / 2.6 cm | 0.63 / 3.0 cm | MAE +0.36 cm (+0.21 to +0.54), p = 0.0004 |
| Image side accuracy | 40% | 10% | McNemar p = 0.0018 |
| Risk ρ vs Cox / MAE | 0.64 / 19.5 pts | 0.45 / 21.1 pts | Δρ −0.19 (−0.48 to +0.05); MAE +1.6 pts (−1.1 to +4.7), p = 0.39 |
| Risk range / survival C-index | 40–75 / 0.52 | 35–78 / 0.50 | — |
| Mean confidence | 0.92 | 0.94 | — |

What the extra slices did and did not do:

- **Volume ranking improved, calibration did not.** Seeing the
  craniocaudal extent orders patients better (ρ 0.85 → 0.92, though
  the paired CI just includes zero), but the estimates stay compressed
  at about half the true volume: median ratio 0.52 vs 0.54, 95% of
  multi-slice estimates below ground truth (vs 85% single-slice), and
  in the top volume quintile the median estimate is 85 cm³ against
  243 cm³ measured (single-slice: 90 cm³). More input does not remove
  the pull toward "typical" values.
- **Diameter got worse despite the center slice being in the stack.**
  Estimates shifted down by 0.36 cm on average; only 3/40 patients
  improved and 27/40 got worse (p = 0.0004), with every estimate still
  below the measured Feret diameter. One plausible mechanism is
  anchoring on the smaller off-center cross-sections; whatever the
  mechanism, extra slices are not free context — they move answers
  that were already as good as this setup gets.
- **Laterality flipped convention, systematically.** Single-slice
  answers had a left bias (30/40 "left_half", 40% correct). With a
  stack, the VLM answered the anatomical side instead of the image
  side: all 25 patients with a non-center ground-truth side were
  flipped (image-left → "right_half", image-right → "left_half"), for
  10% accuracy as asked — but 72.5% if the answers are read as
  anatomical side, vs 40% under that reading for single-slice. The
  perception is arguably better; the coordinate convention silently
  changed with the input format, which is its own deployment hazard.
- **Risk impression did not improve.** ρ vs the Cox percentile fell
  (0.64 → 0.45, paired CI wide), MAE rose slightly, the range stayed
  compressed (35–78, bias +8.3 points in both conditions), and the
  survival C-index stayed at chance (0.50). Texture judgments also
  stayed uncorrelated with radiomics proxies (heterogeneity vs
  intensity SD ρ = −0.01; vs entropy ρ = −0.31; spiculation vs
  sphericity ρ = −0.29).
- **Confidence rose anyway** (0.92 → 0.94; 34/40 answers at 0.95),
  uncorrelated with volume error (ρ = +0.05). More slices bought more
  confidence and better volume ordering — not better measurement.

### Faithfulness audit (report generation)

6 reports from structured features: 64 numeric claims, **0 unsupported**
by the source table. When the VLM is given computed values and asked to
communicate them, it does so faithfully. The failure mode is upstream —
perception and quantification — not downstream narration. This is the
empirical basis for the architecture in oncology-agent: deterministic tools
measure and model; the LLM orchestrates and explains.

## Limitations

- Single VLM, temperature 0, one run per condition, n = 40: estimates
  are directional, CIs wide, and run-to-run variability at temperature
  0 is unmeasured. The five-slice stack spans a fixed ±30 mm; in
  11/40 patients tumor reaches both outer slices, so the stack
  truncates large tumors (a full-volume or extent-adaptive stack might
  rank volume still better, but would also state the extent more
  directly). Stronger VLMs remain untested; the calibration/compression
  pattern is the finding to retest.
- The red contour and scale bar assist the VLM; without them, detection
  and sizing would be worse. This is a best-case setup.
- Heterogeneity/necrosis/spiculation have no human-reader ground truth
  here; radiomics proxies (intensity SD, entropy, sphericity) are
  imperfect references.
- Feret diameter of an irregular GTV exceeds a reader's "largest
  diameter" convention; part of the diameter bias is definitional.
  Volume (unambiguous) shows the same underestimation, so the
  conclusion does not hinge on this.
- Not clinical advice; research evaluation on public data only.

## Data availability, ethics, and intended use

- **Source data.** All imaging and clinical data come from the public
  TCIA NSCLC-Radiomics collection (Lung1; DOI
  [10.7937/K9/TCIA.2015.PF0M9REI](https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI),
  CC BY-NC 3.0). No patient DICOM is shipped in this repository; the
  rendered example slices are derived from that public, de-identified
  collection and labeled only by public TCIA PatientID. See
  [`data/README.md`](data/README.md) for the expected local layout.
- **What is shipped.** Cached model responses, per-patient result rows,
  and summary statistics for the 40 sampled patients
  (`results/`), plus rendered example slices (`examples/`). These make
  the analysis fully reproducible without re-querying the model.
- **External API.** Re-running the evaluation sends rendered CT slices
  to the Gemini API. That is appropriate for this public dataset; do
  not point the harness at private or identifiable patient data without
  the approvals and data-processing agreements such use requires.
- **Intended use.** Research evaluation of model behavior only. The
  VLM outputs studied here are explicitly shown to be miscalibrated
  measurements; nothing in this repository is a diagnostic or
  prognostic tool, and no output should inform patient care.

## Reproduce

From cached responses (no API key, no DICOM) — this is also what CI runs:

```bash
pip install -r requirements.txt
python scripts/reproduce.py
```

Randomness is seeded throughout: the patient sample uses seed 42
(stratified by tumor-volume quintile) and every bootstrap CI uses
seed 0, so regenerated summaries match the committed ones up to
floating-point noise. `requirements.txt` pins the exact environment.

To re-query the model from scratch (needs the TCIA download described
in [`data/README.md`](data/README.md), Cox risk scores from
[oncology-agent](https://github.com/qh2162/oncology-agent), and a
Gemini API key):

```bash
export GEMINI_API_KEY=<your-api-key>
python -m vlm_eval.run_eval --data-root /path/to/nsclc-radiomics --risk-csv /path/to/cohort_risk_scores.csv
python -m vlm_eval.analyze
python -m vlm_eval.run_multislice --data-root /path/to/nsclc-radiomics
python -m vlm_eval.analyze_multislice
python -m vlm_eval.faithfulness
```

Cached responses in `results/cache/` and `results/cache_multislice/`
make re-analysis free; delete a cache file to re-query that patient.
Full per-patient rows: `results/eval_rows.csv` (single-slice) and
`results/multislice_rows.csv` (paired single vs multi); summaries:
`results/summary.json` and `results/multislice_summary.json`;
faithfulness: `results/faithfulness.json`; illustrative cases:
[`examples/example_cases.md`](examples/example_cases.md) and
[`examples/multislice_cases.md`](examples/multislice_cases.md).

## Repository layout

```
vlm_eval/     evaluation code (render, query, score, analyze)
scripts/      reproduce.py — one-command reproduction from cached results
tests/        unit + smoke tests (no network, no DICOM)
results/      cached responses, per-patient rows, summary statistics
examples/     rendered slices/stacks and illustrative cases
data/         data provenance and expected local layout (no DICOM shipped)
```

## Related projects

- [oncology-agent](https://github.com/qh2162/oncology-agent) — trained
  Cox prognostic models plus an LLM agent that orchestrates them; this
  repo supplies the evidence for keeping measurement in trained models.
- [procova-simulation](https://github.com/qh2162/procova-simulation) —
  trial-design simulation for prognostic covariate adjustment, using
  the same NSCLC-Radiomics cohort.
- [medical-vlm-finetune](https://github.com/qh2162/medical-vlm-finetune)
  — companion repository on fine-tuning medical vision-language models.

## Citation

```bibtex
@software{huang2026medicalvlmeval,
  author  = {Huang, Qiao},
  title   = {Medical {VLM} Evaluation: Where Vision-Language Intuition Fails},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/qh2162/medical-vlm-eval},
  license = {MIT}
}
```

Please also cite the source dataset: TCIA NSCLC-Radiomics,
DOI [10.7937/K9/TCIA.2015.PF0M9REI](https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI).

## License

Code and documentation are released under the [MIT License](LICENSE).
The underlying TCIA data remain under their original CC BY-NC 3.0 terms.
Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md).
