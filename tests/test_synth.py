"""Tests for the synthetic scan renderer used by the scan-step tests."""

from __future__ import annotations

from pathlib import Path

import cv2
from PIL import Image
from synth import SCAN_NAMES, SynthConfig, render_scans, to_frame

from rea_pcb.pcb_model import PcbModel


def _bright_blobs(path: Path) -> int:
    gray = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    n, _ = cv2.connectedComponents(mask)
    return n - 2  # minus label 0 (dark) and the white background around the board


def test_five_files_with_dpi(hl_scans: Path) -> None:
    folder = hl_scans
    for name in SCAN_NAMES:
        with Image.open(folder / f"{name}.png") as img:
            assert round(img.info["dpi"][0]) == 1200


def test_backlit_shows_every_hole(hl_model: PcbModel, hl_scans: Path) -> None:
    folder = hl_scans
    holes = len(hl_model.vias) + sum(p.hole > 0 for q in hl_model.parts for p in q.pads)
    assert holes == 29
    assert _bright_blobs(folder / "backlit.png") == holes


def test_same_seed_same_bytes(hl_model: PcbModel, tmp_path: Path) -> None:
    a = render_scans(hl_model, tmp_path / "a", SynthConfig(seed=3))
    b = render_scans(hl_model, tmp_path / "b", SynthConfig(seed=3))
    for name in SCAN_NAMES:
        assert (a / f"{name}.png").read_bytes() == (b / f"{name}.png").read_bytes()


def test_to_frame_lands_vias_on_bright_holes(hl_model: PcbModel, tmp_path: Path) -> None:
    cfg = SynthConfig(rotation_deg=37.0)
    folder = render_scans(hl_model, tmp_path / "scans", cfg)
    gray = cv2.cvtColor(cv2.imread(str(folder / "backlit.png")), cv2.COLOR_BGR2GRAY)
    ppm = cfg.dpi / 1000
    for v in hl_model.vias:
        fx, fy = to_frame(folder, v.x, v.y)
        col = int(round(fx * ppm * (1 + cfg.scale_error)))
        row = int(round(gray.shape[0] - fy * ppm))
        assert gray[row, col] > 200, (v, fx, fy)
