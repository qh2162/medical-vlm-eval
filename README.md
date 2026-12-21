# Medical VLM Evaluation: Where Vision-Language Intuition Fails

Author: Qiao Huang (qh2162)

Companion to [oncology-agent](https://github.com/qh2162/oncology-agent).
That project showed a trained Cox model beats LLM intuition
for prognostic risk. This repo quantifies that claim directly: a
general-purpose vision-language model (Gemini 3.5 Flash-Lite) reads a
single tumor-centered CT slice per patient and answers structured
questions; every answer is scored against measured ground truth
(segmented tumor volume/diameter), the trained Cox model's risk
percentile, and actual survival.

**Headline: the VLM ranks tumor size well but misjudges absolute size,
texture, location, and risk calibration — with high stated confidence.
It is a good interface and a poor measurement instrument. Trained
models should compute; VLMs should communicate.**

## Methods

```mermaid
flowchart LR
    A[TCIA NSCLC-Radiomics<br/>422 CT + RTSTRUCT] --> B[Stratified sample<br/>40 patients, volume quintiles]
    B --> C[Render largest-tumor<br/>axial slice, contour + 5 cm bar]
    C --> D[Gemini VLM<br/>structured JSON, temp 0]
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
- Faithfulness audit: for 6 patients, the VLM writes a prognostic
  report from the structured feature table only; every number in the
  report is checked against source values.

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

### Faithfulness audit (report generation)

6 reports from structured features: 64 numeric claims, **0 unsupported**
by the source table. When the VLM is given computed values and asked to
communicate them, it does so faithfully. The failure mode is upstream —
perception and quantification — not downstream narration. This is the
empirical basis for the architecture in oncology-agent: deterministic tools
measure and model; the LLM orchestrates and explains.

## Limitations

- Single slice, single VLM, temperature 0, n = 40: estimates are
  directional, CIs wide. Multi-slice/3D input and stronger VLMs would
  likely improve size ranking; the calibration/compression pattern is
  the finding to retest.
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

## Reproduce

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=<your-api-key>
python -m vlm_eval.run_eval --data-root /path/to/nsclc-radiomics --risk-csv /path/to/cohort_risk_scores.csv
python -m vlm_eval.analyze
python -m vlm_eval.faithfulness
python tests/test_smoke.py
```

Cached responses in `results/cache/` make re-analysis free; delete a
cache file to re-query that patient. Full per-patient rows:
`results/eval_rows.csv`; summary: `results/summary.json`;
faithfulness: `results/faithfulness.json`; illustrative cases:
`examples/example_cases.md`.
