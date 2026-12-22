# Multi-slice example cases

Same three patients as `example_cases.md`. Each strip shows the five
input slices inferior to superior (-30, -15, 0, +15, +30 mm from the
largest-tumor-area slice, center panel), rendered at half size for
display; the model received each slice at 512x512 as a separate labeled
image. Red contour = gross tumor where present; yellow bar = 5 cm.

## LUNG1-281 (small tumor, contour on 1 of 5 slices)

![Five-panel strip of axial CT slices for patient LUNG1-281, inferior to superior, with the red tumor contour visible on the center panel only](multislice/LUNG1-281_stack.png)

*Figure — Five-slice stack for LUNG1-281, inferior (left) to superior (right); center panel is the largest-tumor slice. Shown at half size; the model received each slice at 512x512.*

- Ground truth: volume 3.2 cm3, axial diameter 2.3 cm, image side
  left_half, Cox risk percentile 18
- Single-slice: diameter 2.1 cm, volume 4.5 cm3, image side left_half,
  risk percentile 45, confidence 0.90
- Multi-slice: diameter 2.1 cm, volume 8.5 cm3, image side right_half,
  risk percentile 55, confidence 0.95
- Multi-slice rationale: The tumor is located in the right upper chest
  apex with moderately irregular borders and visible extension across a
  few slices.

The four contour-free slices bound this tumor's extent, yet the volume
estimate moved away from ground truth (4.5 to 8.5 cm3 against 3.2 cm3)
and the side answer flipped to the anatomical side.

## LUNG1-362 (mid-size tumor, contour on 4 of 5 slices)

![Five-panel strip of axial CT slices for patient LUNG1-362, inferior to superior, with the red tumor contour visible on four of the five panels](multislice/LUNG1-362_stack.png)

*Figure — Five-slice stack for LUNG1-362, inferior (left) to superior (right); center panel is the largest-tumor slice. Shown at half size; the model received each slice at 512x512.*

- Ground truth: volume 56.7 cm3, axial diameter 7.5 cm, image side
  right_half, Cox risk percentile 64
- Single-slice: diameter 4.2 cm, volume 35.0 cm3, image side center,
  risk percentile 70, confidence 0.90
- Multi-slice: diameter 3.8 cm, volume 25.5 cm3, image side left_half,
  risk percentile 70, confidence 0.90
- Multi-slice rationale: The tumor is located in the left hilum with
  involvement extending across multiple slices, accompanied by regional
  soft tissue changes and pleural effusion.

## LUNG1-377 (largest tumor, contour on 5 of 5 slices)

![Five-panel strip of axial CT slices for patient LUNG1-377, inferior to superior, with the red tumor contour visible on all five panels](multislice/LUNG1-377_stack.png)

*Figure — Five-slice stack for LUNG1-377, inferior (left) to superior (right); center panel is the largest-tumor slice. Shown at half size; the model received each slice at 512x512.*

- Ground truth: volume 462.5 cm3, axial diameter 9.1 cm, image side
  center, Cox risk percentile 98
- Single-slice: diameter 7.5 cm, volume 150.0 cm3, image side center,
  risk percentile 75, confidence 0.95
- Multi-slice: diameter 6.8 cm, volume 185.0 cm3, image side center,
  risk percentile 75, confidence 0.95
- Multi-slice rationale: Large anterior mediastinal/retrosternal mass
  invading local structures with a well-defined lobulated margin across
  multiple axial slices.

Even with tumor visible on every slice of the stack, the volume
estimate reaches only 40% of the segmented volume and the risk
impression stops at the same 75th percentile as the single-slice read.
