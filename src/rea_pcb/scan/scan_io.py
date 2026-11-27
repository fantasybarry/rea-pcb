"""Load the five scans of a board, and calibrate a scanner's scale against a known board."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from rea_pcb.model import BoardError
from rea_pcb.pcb_model import PcbModel
from rea_pcb.scan.register import (
    board_contour,
    bright_blobs,
    fit_points,
    px_to_mils,
    rect_guesses,
)

logger = logging.getLogger(__name__)

SCAN_NAMES = ("top", "bottom", "bare_top", "bare_bottom", "backlit")
MIN_DPI = 1200
_EXTS = (".png", ".tif", ".tiff", ".jpg", ".jpeg")


@dataclass(frozen=True)
class ScanSet:
    """The five scans of one board as RGB uint8 arrays, all at one resolution."""

    name: str
    images: Mapping[str, np.ndarray]
    dpi: float


@dataclass(frozen=True)
class Calibration:
    """Per-scanner scale correction: true mils = nominal mils * scale (x along the scan rows)."""

    scanner: str
    scale_x: float = 1.0
    scale_y: float = 1.0


def _find(folder: Path, name: str) -> Path | None:
    for f in sorted(folder.iterdir()):
        if f.stem.lower() == name and f.suffix.lower() in _EXTS:
            return f
    return None


def _open(path: Path, dpi: float | None) -> tuple[np.ndarray, float]:
    try:
        with Image.open(path) as img:
            found = img.info.get("dpi")
            rgb = np.asarray(img.convert("RGB"))
    except (OSError, UnidentifiedImageError) as exc:
        raise BoardError(f"{path}: not an image ({exc})") from exc
    if path.suffix.lower() in (".jpg", ".jpeg"):
        logger.warning("%s is a JPEG; compression blurs thin traces, prefer PNG or TIFF", path.name)
    if dpi is None:
        if not found:
            raise BoardError(f"{path}: no dpi in the file; pass --dpi with the scan resolution")
        dpi = round(float(found[0]), 1)  # PNG stores dots per metre: 1200 reads as 1199.99
    if round(dpi) < MIN_DPI:
        raise BoardError(f"{path}: {dpi:g} dpi, at least {MIN_DPI} needed")
    return rgb, dpi


def load_scans(folder: Path, dpi: float | None = None) -> ScanSet:
    """Load top, bottom, bare_top, bare_bottom and backlit from folder (png, tif or jpg)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise BoardError(f"{folder}: not a folder")
    paths = {name: _find(folder, name) for name in SCAN_NAMES}
    missing = [name for name, p in paths.items() if p is None]
    if missing:
        raise BoardError(f"{folder}: missing: {', '.join(missing)}")
    images: dict[str, np.ndarray] = {}
    dpis: set[float] = set()
    for name, path in paths.items():
        assert path is not None
        images[name], found = _open(path, dpi)
        dpis.add(round(found, 1))
    if len(dpis) > 1:
        raise BoardError(
            f"{folder}: scans have different resolutions {sorted(dpis)}; rescan at one"
        )
    return ScanSet(folder.name, images, dpis.pop())


def calibrate(
    backlit: Path, known: PcbModel, scanner: str, dpi: float | None = None
) -> Calibration:
    """Measure the scanner's x and y scale from a backlit scan of a board whose PcbDoc we have."""
    img, found = _open(Path(backlit), dpi)
    ppm = found / 1000
    contour = board_contour(img, Path(backlit).name)
    holes_px = bright_blobs(img, contour)
    dst = px_to_mils(holes_px[:, :2], ppm)
    src = np.array(
        [(v.x, v.y) for v in known.vias]
        + [(p.x, p.y) for part in known.parts for p in part.pads if p.hole > 0],
        float,
    )
    if len(src) < 3 or len(dst) < 3:
        raise BoardError("calibration needs a board with at least 3 holes")
    outline = np.array(known.outline.exterior.coords, float)
    guesses = rect_guesses(outline, px_to_mils(contour.reshape(-1, 2), ppm), mirror=False)
    a, rms, n = fit_points(src, dst, guesses)
    logger.info("calibration on %d holes, rms %.2f mil", n, rms)
    return Calibration(
        scanner, float(1 / np.linalg.norm(a[0, :2])), float(1 / np.linalg.norm(a[1, :2]))
    )


def load_calibration(path: Path, scanner: str) -> Calibration:
    """Read one scanner's correction; without a file or entry, no correction (with a warning)."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    entry = data.get(scanner)
    if not isinstance(entry, dict):
        logger.warning("no calibration for scanner %r in %s; scale is not corrected", scanner, path)
        return Calibration(scanner)
    return Calibration(scanner, float(entry["scale_x"]), float(entry["scale_y"]))


def save_calibration(path: Path, cal: Calibration) -> None:
    """Write or replace one scanner's entry, keeping the others."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    entry = asdict(cal)
    entry.pop("scanner")
    data[cal.scanner] = entry
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
