# Data

No patient DICOM is shipped in this repo. Inputs come from the public
TCIA NSCLC-Radiomics collection (Lung1; DOI 10.7937/K9/TCIA.2015.PF0M9REI,
CC BY-NC 3.0): 422 NSCLC patients, CT + RTSTRUCT + clinical/survival.

Expected local layout (same layout as oncology-agent):

    <data-root>/output/features_merged_clinical.csv
    <data-root>/output/series_list.csv
    <data-root>/data/dicom/<SeriesInstanceUID>/*.dcm

Cox risk scores per patient come from oncology-agent's trained models
(clinical-only and clinical+imaging; internal CV C-index 0.554 / 0.608).

Rendered example slices in `examples/slices/` are derived from the
public TCIA data and labeled only by public TCIA PatientID.

## Availability and terms

- Download the collection from The Cancer Imaging Archive (TCIA) under
  its CC BY-NC 3.0 terms and cite DOI 10.7937/K9/TCIA.2015.PF0M9REI.
- The Cox risk-score CSV (`cohort_risk_scores.csv`, one row per patient
  with `risk_clinical` and `risk_clinical_plus_imaging` columns) is
  produced by the companion
  [oncology-agent](https://github.com/qh2162/oncology-agent) repository.
- This repository ships only derived artifacts: rendered example slices
  labeled by public TCIA PatientID, cached model responses, and result
  tables. Re-running the evaluation sends rendered slices to the Gemini
  API; only do this with data you are permitted to share with that
  service. See "Data availability, ethics, and intended use" in the
  top-level README.
