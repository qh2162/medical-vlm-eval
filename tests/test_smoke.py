"""Smoke tests: no network, no DICOM needed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vlm_eval.analyze import harrell_c
from vlm_eval.faithfulness import audit_numbers
from vlm_eval.render import axial_feret_mm
import numpy as np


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


if __name__ == "__main__":
    test_harrell_c_perfect_and_reversed()
    test_feret()
    test_audit()
    print("smoke ok")
