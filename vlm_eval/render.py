"""Render tumor-centered axial CT slices from NSCLC-Radiomics DICOM.

For each patient: locate CT + RTSTRUCT via the TCIA series list,
rasterize the union of GTV/tumor ROIs (aligned by SOP Instance UID),
pick the axial slice with the largest tumor area, window it
(soft-tissue WL 40 / WW 400), draw the tumor contour in red and a
5 cm scale bar, and save a 512x512 PNG. Also returns ground-truth
measurements for that slice (axial Feret diameter, image side).
"""
from __future__ import annotations

import csv
import glob
from pathlib import Path

import numpy as np


def _series_rows(series_list_csv: Path, patient_id: str) -> list[dict]:
    with open(series_list_csv, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("PatientID") == patient_id]


def load_volume_and_mask(dicom_dir: Path, series_list_csv: Path,
                         patient_id: str) -> tuple[np.ndarray, np.ndarray, list[float], float]:
    """Return (volume HU array [row,col,z], mask bool, pixel_spacing, dz)."""
    import pydicom
    from skimage.draw import polygon as draw_polygon

    rows = _series_rows(series_list_csv, patient_id)
    ct = [r for r in rows if r.get("Modality") == "CT"]
    rt = [r for r in rows if r.get("Modality") == "RTSTRUCT"]
    if not ct or not rt:
        raise FileNotFoundError(f"{patient_id}: CT/RTSTRUCT not in series list")
    ct_dir = dicom_dir / ct[0]["SeriesInstanceUID"]
    rt_files = sorted(glob.glob(str(dicom_dir / rt[0]["SeriesInstanceUID"] / "*.dcm")))
    files = sorted(glob.glob(str(ct_dir / "*.dcm")))
    if not files or not rt_files:
        raise FileNotFoundError(f"{patient_id}: DICOM missing under {dicom_dir}")
    slices = [pydicom.dcmread(f) for f in files]
    slices.sort(key=lambda d: float(d.ImagePositionPatient[2]))
    sop = {str(d.SOPInstanceUID): i for i, d in enumerate(slices)}
    d0 = slices[0]
    mask = np.zeros((int(d0.Rows), int(d0.Columns), len(slices)), bool)
    rt_ds = pydicom.dcmread(rt_files[0])
    names = {int(x.ROINumber): str(x.ROIName) for x in rt_ds.StructureSetROISequence}
    for rc in rt_ds.ROIContourSequence:
        name = names.get(int(rc.ReferencedROINumber), "")
        if not any(k in name.lower() for k in ("gtv", "tumor", "tumour")):
            continue
        for contour in getattr(rc, "ContourSequence", []):
            try:
                uid = str(contour.ContourImageSequence[0].ReferencedSOPInstanceUID)
            except Exception:
                continue
            if uid not in sop:
                continue
            z = sop[uid]
            d = slices[z]
            ipp = np.array(d.ImagePositionPatient, float)
            ps = np.array(d.PixelSpacing, float)
            pts = np.array(contour.ContourData, float).reshape(-1, 3)
            col = (pts[:, 0] - ipp[0]) / ps[1]
            row = (pts[:, 1] - ipp[1]) / ps[0]
            rr, cc = draw_polygon(row, col, shape=mask.shape[:2])
            mask[rr, cc, z] = True
    vol = np.stack(
        [d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1))
         + float(getattr(d, "RescaleIntercept", 0)) for d in slices], axis=-1)
    ps = [float(x) for x in d0.PixelSpacing]  # row, col mm
    zs = sorted(float(d.ImagePositionPatient[2]) for d in slices)
    dz = float(np.median(np.diff(zs))) if len(zs) > 1 else 1.0
    return vol, mask, ps, abs(dz)


def axial_feret_mm(mask2d: np.ndarray, ps: list[float]) -> float:
    """Max pairwise distance (mm) between tumor pixels on one slice."""
    coords = np.argwhere(mask2d).astype(float)
    if len(coords) == 0:
        return float("nan")
    coords[:, 0] *= ps[0]
    coords[:, 1] *= ps[1]
    if len(coords) > 800:  # subsample boundary-ish points for speed
        idx = np.linspace(0, len(coords) - 1, 800).astype(int)
        coords = coords[idx]
    d = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1))
    return float(d.max())


def render_slice(vol: np.ndarray, mask: np.ndarray, ps: list[float],
                 out_png: Path, size: int = 512) -> dict:
    """Render largest-tumor-area slice; return slice ground truth."""
    areas = mask.sum(axis=(0, 1))
    z = int(np.argmax(areas))
    return render_slice_at(vol, mask, ps, z, out_png, size=size)


def render_slice_at(vol: np.ndarray, mask: np.ndarray, ps: list[float], z: int,
                    out_png: Path, size: int = 512) -> dict:
    """Render axial slice ``z`` (contour + 5 cm bar); return slice ground truth."""
    from PIL import Image, ImageDraw
    from scipy import ndimage

    areas = mask.sum(axis=(0, 1))
    img = vol[:, :, z]
    m = mask[:, :, z]
    lo, hi = 40 - 200, 40 + 200  # soft-tissue window
    gray = np.clip((img - lo) / (hi - lo), 0, 1)
    rgb = np.stack([gray] * 3, axis=-1)
    edge = m & ~ndimage.binary_erosion(m)
    rgb[edge] = [1.0, 0.1, 0.1]
    pil = Image.fromarray((rgb * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)
    draw = ImageDraw.Draw(pil)
    # 5 cm scale bar: image width = cols * col-spacing mm
    width_mm = vol.shape[1] * ps[1]
    bar_px = int(50.0 / width_mm * size)
    x0, y0 = 16, size - 24
    draw.rectangle([x0, y0, x0 + bar_px, y0 + 5], fill=(255, 255, 0))
    draw.text((x0, y0 - 14), "5 cm", fill=(255, 255, 0))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    pil.save(out_png)
    rows, cols = np.where(m)
    if len(cols):
        centroid_col_frac = float(cols.mean() / mask.shape[1])
        side = ("left_half" if centroid_col_frac < 0.42 else
                "right_half" if centroid_col_frac > 0.58 else "center")
        diameter_mm = axial_feret_mm(m, ps)
    else:  # stack slice beyond the tumor: no contour, no side
        centroid_col_frac = None
        side = None
        diameter_mm = None
    return {
        "slice_index": z,
        "slice_tumor_pixels": int(areas[z]),
        "axial_diameter_mm": diameter_mm,
        "centroid_col_frac": centroid_col_frac,
        "image_side": side,
        "png": str(out_png),
    }


# Fixed physical offsets (mm) from the largest-tumor-area slice. A fixed
# spacing keeps the input comparable across patients and states no numeric
# tumor extent beyond what the images themselves show: outer slices with no
# contour bound the craniocaudal extent, slices still inside tumor show it
# continues past the stack.
MULTISLICE_OFFSETS_MM = (-30.0, -15.0, 0.0, 15.0, 30.0)


def multislice_indices(mask: np.ndarray, dz: float,
                       offsets_mm=MULTISLICE_OFFSETS_MM) -> tuple[int, list[int]]:
    """Return (center z, [z per offset]) clamped to the volume.

    Slices are sorted by ascending ImagePositionPatient z, so a negative
    offset is inferior and a positive offset is superior.
    """
    areas = mask.sum(axis=(0, 1))
    center = int(np.argmax(areas))
    zs = [int(min(max(center + round(off / dz), 0), mask.shape[2] - 1))
          for off in offsets_mm]
    return center, zs


def render_multislice(vol: np.ndarray, mask: np.ndarray, ps: list[float], dz: float,
                      out_dir: Path,
                      patient_id: str, size: int = 512,
                      offsets_mm=MULTISLICE_OFFSETS_MM) -> list[dict]:
    """Render the multi-slice stack; one dict per slice, inferior first."""
    center, zs = multislice_indices(mask, dz, offsets_mm)
    out = []
    for i, (off, z) in enumerate(zip(offsets_mm, zs, strict=True)):
        png = out_dir / f"{patient_id}_ms{i + 1}.png"
        rec = render_slice_at(vol, mask, ps, z, png, size=size)
        rec.update({
            "stack_position": i + 1,
            "offset_mm_nominal": float(off),
            "offset_mm_actual": float((z - center) * dz),
            "center_slice_index": center,
        })
        out.append(rec)
    return out


def save_montage(pngs: list[Path], out_png: Path, panel: int = 256) -> Path:
    """Tile slice PNGs into one horizontal strip for documentation."""
    from PIL import Image

    strip = Image.new("RGB", (panel * len(pngs), panel), (0, 0, 0))
    for i, p in enumerate(pngs):
        strip.paste(Image.open(p).convert("RGB").resize((panel, panel)), (i * panel, 0))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    strip.save(out_png, optimize=True)
    return out_png
