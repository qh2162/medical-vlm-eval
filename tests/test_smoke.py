"""Smoke tests: no network, no DICOM needed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from vlm_eval.analyze import harrell_c
from vlm_eval.faithfulness import audit_numbers
from vlm_eval.render import axial_feret_mm, multislice_indices


def test_harrell_c_perfect_and_reversed():
    t = [10, 20, 30, 40]
    e = [1, 1, 1, 1]
    assert harrell_c(t, e, [4, 3, 2, 1]) == 1.0
    assert harrell_c(t, e, [1, 2, 3, 4]) == 0.0


def test_feret():
    m = np.zeros((20, 20), bool)
    m[5, 5] = m[5, 15] = True
    assert abs(axial_feret_mm(m, [1.0, 1.0]) - 10.0) < 1e-9


def test_audit():
    src = {"age": 70.0, "shape_volume_cm3": 50.0, "shape_max_diameter_mm": 60.0}
    a = audit_numbers("Age 70, volume 50 cm3, diameter 6 cm, stage 9.", src)
    assert a["n_numbers"] == 4
    assert a["unsupported"] == [9.0]


def test_multislice_indices():
    m = np.zeros((4, 4, 41), bool)
    m[1:3, 1:3, 20] = True  # largest area at z=20
    m[1, 1, 15] = m[1, 1, 25] = True
    center, zs = multislice_indices(m, dz=3.0)
    assert center == 20
    assert zs == [10, 15, 20, 25, 30]
    # Clamping at the volume edge.
    m2 = np.zeros((4, 4, 10), bool)
    m2[1:3, 1:3, 2] = True
    assert multislice_indices(m2, dz=3.0)[1][0] == 0


if __name__ == "__main__":
    test_harrell_c_perfect_and_reversed()
    test_feret()
    test_audit()
    test_multislice_indices()
    print("smoke ok")
