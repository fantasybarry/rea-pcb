"""Tests for scan/scan_io.py: loading the five scans and scanner calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from synth import SCAN_NAMES

from rea_pcb.model import BoardError
from rea_pcb.pcb_model import PcbModel
from rea_pcb.scan.scan_io import (
    Calibration,
    calibrate,
    load_calibration,
    load_scans,
    save_calibration,
)


def _blank_scans(folder: Path, dpi: int | None, names: tuple[str, ...] = SCAN_NAMES) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        img = Image.fromarray(np.full((40, 60, 3), 240, np.uint8))
        img.save(folder / f"{name}.png", **({"dpi": (dpi, dpi)} if dpi else {}))
    return folder


def test_loads_the_five(hl_scans: Path) -> None:
    s = load_scans(hl_scans)
    assert set(s.images) == set(SCAN_NAMES)
    assert s.dpi == 1200
    assert s.images["top"].dtype == np.uint8 and s.images["top"].shape[2] == 3


def test_missing_scan_is_named(tmp_path: Path) -> None:
    folder = _blank_scans(tmp_path / "b", 1200, SCAN_NAMES[:3] + SCAN_NAMES[4:])
    with pytest.raises(BoardError, match="missing: bare_bottom"):
        load_scans(folder)


def test_low_dpi(tmp_path: Path) -> None:
    with pytest.raises(BoardError, match=r"600 dpi.*at least 1200"):
        load_scans(_blank_scans(tmp_path / "b", 600))


def test_no_dpi_metadata_asks_for_flag(tmp_path: Path) -> None:
    folder = _blank_scans(tmp_path / "b", None)
    with pytest.raises(BoardError, match="--dpi"):
        load_scans(folder)
    assert load_scans(folder, dpi=1200).dpi == 1200


def test_calibration_recovers_scale(hl_model: PcbModel, hl_scans: Path) -> None:
    cal = calibrate(hl_scans / "backlit.png", hl_model, "flatbed-1")
    assert cal.scanner == "flatbed-1"
    assert abs(cal.scale_x - 1 / 1.003) < 0.0005
    assert abs(cal.scale_y - 1.0) < 0.0005


def test_calibration_file_keeps_other_scanners(tmp_path: Path) -> None:
    f = tmp_path / "scanner-calibration.json"
    save_calibration(f, Calibration("a", 0.997, 1.001))
    save_calibration(f, Calibration("b", 1.002, 0.999))
    assert load_calibration(f, "a") == Calibration("a", 0.997, 1.001)
    assert load_calibration(f, "b") == Calibration("b", 1.002, 0.999)
    assert load_calibration(f, "unknown") == Calibration("unknown")
    assert load_calibration(tmp_path / "none.json", "a") == Calibration("a")
