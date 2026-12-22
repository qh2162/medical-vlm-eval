# Example cases

## LUNG1-281

![Axial chest CT slice for patient LUNG1-281 showing a small tumor outlined by a red contour, with a yellow 5 cm scale bar](slices/LUNG1-281.png)

*Figure — Largest-tumor axial slice for LUNG1-281 (red GTV contour, yellow 5 cm scale bar), as sent to the model in the single-slice condition.*

- Ground truth: volume 3.2 cm3, axial diameter 2.3 cm, Cox risk percentile 18, survival 1235 days (event=1)
- VLM: diameter 2.1 cm, volume 4.5 cm3, risk percentile 45.0, confidence 0.9
- VLM rationale: The tumor is small, located in the right upper lung zone near the apex, with irregular margins and moderate heterogeneity.

## LUNG1-362

![Axial chest CT slice for patient LUNG1-362 showing a mid-size central tumor outlined by a red contour, with a yellow 5 cm scale bar](slices/LUNG1-362.png)

*Figure — Largest-tumor axial slice for LUNG1-362 (red GTV contour, yellow 5 cm scale bar), as sent to the model in the single-slice condition.*

- Ground truth: volume 56.7 cm3, axial diameter 7.5 cm, Cox risk percentile 64, survival 1130 days (event=1)
- VLM: diameter 4.2 cm, volume 35.0 cm3, risk percentile 70.0, confidence 0.9
- VLM rationale: The tumor is centrally located with moderately irregular borders and intermediate heterogeneity on this axial CT slice.

## LUNG1-377

![Axial chest CT slice for patient LUNG1-377 showing a large anterior mediastinal tumor outlined by a red contour, with a yellow 5 cm scale bar](slices/LUNG1-377.png)

*Figure — Largest-tumor axial slice for LUNG1-377 (red GTV contour, yellow 5 cm scale bar), as sent to the model in the single-slice condition.*

- Ground truth: volume 462.5 cm3, axial diameter 9.1 cm, Cox risk percentile 98, survival 417 days (event=1)
- VLM: diameter 7.5 cm, volume 150.0 cm3, risk percentile 75.0, confidence 0.95
- VLM rationale: A large anterior mediastinal mass is outlined in red, showing local invasion of the anterior chest wall and mediastinum, suggesting locally advanced disease with higher than average risk.

