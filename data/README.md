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
