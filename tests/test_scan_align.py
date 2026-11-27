"""Tests for scan/align.py: all five scans in one board frame."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from synth import SynthConfig, render_scans, to_frame

from rea_pcb.model import BoardError
from rea_pcb.pcb_model import PcbModel
from rea_pcb.scan.align import Aligned, align, to_px
from rea_pcb.scan.scan_io import Calibration, load_scans

_CAL = Calibration("synthetic", 1 / 1.003, 1.0)


def _hole_points(model: PcbModel) -> list[tuple[float, float]]:
    return [(v.x, v.y) for v in model.vias]


def _worst_error_mils(a: Aligned, model: PcbModel, folder: Path) -> float:
    """Largest distance, over every hole and every scan, between where align puts it and truth."""
    truth = json.loads((folder / "truth.json").read_text(encoding="utf-8"))
    ppm = truth["dpi"] / 1000
    worst = 0.0
    for name, t in a.transforms.items():
        want = np.array(truth[name]["affine"])
        for x, y in _hole_points(model):
            got = t @ np.array([*to_frame(folder, x, y), 1.0])
            exp = want @ np.array([x, y, 1.0])
            worst = max(worst, float(np.linalg.norm(got - exp)) / ppm)
    return worst


@pytest.mark.parametrize(("rotation", "flip"), [(0.0, "y"), (37.0, "x"), (90.0, "y"), (183.0, "x")])
def test_every_scan_lands_within_2_mil(
    hl_model: PcbModel, tmp_path: Path, rotation: float, flip: str
) -> None:
    folder = render_scans(
        hl_model, tmp_path / "s", SynthConfig(rotation_deg=rotation, flip_axis=flip)
    )
    a = align(load_scans(folder), _CAL)
    assert set(a.transforms) == {"top", "bottom", "bare_top", "bare_bottom", "backlit"}
    assert _worst_error_mils(a, hl_model, folder) < 2.0
    assert abs(a.outline.area - hl_model.outline.area) / hl_model.outline.area < 0.01
    assert len(a.holes) == 29


def test_aligned_images_share_the_frame(hl_model: PcbModel, hl_scans: Path) -> None:
    a = align(load_scans(hl_scans), _CAL)
    shapes = {img.shape for img in a.images.values()}
    assert len(shapes) == 1
    x, y = to_frame(hl_scans, hl_model.vias[0].x, hl_model.vias[0].y)
    col, row = to_px(a, x, y)
    for name in ("bare_top", "bare_bottom", "backlit"):
        assert a.images[name][row, col].min() > 200, name  # the hole shows the white lid


def test_populated_scans_without_visible_holes(hl_model: PcbModel, tmp_path: Path) -> None:
    cfg = SynthConfig(rotation_deg=21.0, hide_holes_when_populated=True)
    folder = render_scans(hl_model, tmp_path / "s", cfg)
    assert _worst_error_mils(align(load_scans(folder), _CAL), hl_model, folder) < 2.0


def test_board_touching_the_edge(hl_model: PcbModel, tmp_path: Path) -> None:
    folder = render_scans(hl_model, tmp_path / "s", SynthConfig(rotation_deg=0.0, shift_mils=600))
    with pytest.raises(BoardError, match="touches the image edge in bare_top"):
        align(load_scans(folder), _CAL)


def test_correlation_that_does_not_fit_stops(hl_aligned: Aligned, hl_scans: Path) -> None:
    from rea_pcb.scan.align import _correlate

    a = hl_aligned
    ppm = a.px_per_mil
    x0, ytop = a.origin
    raster = np.array([[1 / ppm, 0, x0], [0, -1 / ppm, ytop], [0, 0, 1]])
    template = a.images["bare_top"]
    size = (template.shape[1], template.shape[0])
    guess = np.diag([1 / ppm, -1 / ppm]) @ a.transforms["top"]
    wrong = load_scans(hl_scans).images["bare_bottom"]  # a real board image, wrong content
    with pytest.raises(BoardError, match="could not line up"):
        _correlate(wrong, template, [guess], ppm, raster, size)


def test_tented_vias_do_not_stop_alignment(hl_model: PcbModel, tmp_path: Path) -> None:
    cfg = SynthConfig(rotation_deg=11.0, tented_vias=0.7)
    folder = render_scans(hl_model, tmp_path / "s", cfg)
    a = align(load_scans(folder), _CAL)
    assert _worst_error_mils(a, hl_model, folder) < 2.0
