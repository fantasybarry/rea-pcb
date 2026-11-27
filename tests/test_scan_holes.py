"""Tests for scan/holes.py: vias, through-hole pads, mounting holes, and the inner-layer stop."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from shapely import maximum_inscribed_circle, union_all
from shapely.geometry import Point
from synth import Plant, SynthConfig, calibration_for, render_scans, to_frame

from rea_pcb.model import BoardError
from rea_pcb.pcb_model import PadGeom, PartGeom, PcbModel, ViaGeom, pad_polygon
from rea_pcb.scan.align import Aligned, align
from rea_pcb.scan.copper_img import find_copper
from rea_pcb.scan.holes import Hole, find_holes
from rea_pcb.scan.scan_io import load_scans


def _free_spots(model: PcbModel, n: int, clearance: float = 45.0) -> list[tuple[float, float]]:
    """The n most open points on the board, at least `clearance` from any copper or hole."""
    free = model.outline.buffer(-20).difference(
        union_all(
            [
                *model.copper.values(),
                *(pad_polygon(p) for q in model.parts for p in q.pads),
                *(Point(v.x, v.y).buffer(v.diameter) for v in model.vias),
            ]
        )
    )
    spots: list[tuple[float, float]] = []
    for _ in range(n):
        circle = maximum_inscribed_circle(free)
        centre = Point(circle.coords[0])
        assert circle.length >= clearance, f"only {circle.length:.0f} mil free"
        spots.append((centre.x, centre.y))
        free = free.difference(centre.buffer(3 * clearance))
    return spots


def _holes_of(model: PcbModel, tmp: Path, cfg: SynthConfig) -> tuple[tuple[Hole, ...], Path]:
    folder = render_scans(model, tmp, cfg)
    a: Aligned = align(load_scans(folder), calibration_for(cfg))
    return find_holes(a, find_copper(a)), folder


def _near(holes: tuple[Hole, ...], x: float, y: float) -> Hole:
    return min(holes, key=lambda h: (h.x - x) ** 2 + (h.y - y) ** 2)


def test_hl1111_vias(hl_aligned: Aligned) -> None:
    holes = find_holes(hl_aligned, find_copper(hl_aligned))
    assert len(holes) == 29
    assert {h.kind for h in holes} == {"via"}


def test_tht_pads_and_a_mounting_hole(hl_model: PcbModel, tmp_path: Path) -> None:
    (hx, hy), (mx, my) = _free_spots(hl_model, 2)
    header = PartGeom(
        "J9",
        "HDR",
        "HDR1X2",
        "top",
        hx,
        hy,
        0.0,
        (
            PadGeom("1", hx - 50, hy, 64, 64, 0.0, True, None, 36),
            PadGeom("2", hx + 50, hy, 64, 64, 0.0, False, None, 36),
        ),
    )
    model = replace(hl_model, parts=(*hl_model.parts, header))
    cfg = SynthConfig(plants=(Plant("hole", "top", ((mx, my),), width=60),))
    holes, folder = _holes_of(model, tmp_path, cfg)
    assert _near(holes, *to_frame(folder, hx - 25, hy)).kind == "pad"
    assert _near(holes, *to_frame(folder, hx + 25, hy)).kind == "pad"
    assert _near(holes, *to_frame(folder, mx, my)).kind == "mounting"
    assert sum(h.kind == "via" for h in holes) == 29


def test_isolated_via_means_inner_layers(hl_model: PcbModel, tmp_path: Path) -> None:
    ((x, y),) = _free_spots(hl_model, 1)
    model = replace(hl_model, vias=(*hl_model.vias, ViaGeom(x, y, 24, 12)))
    with pytest.raises(BoardError, match="inner layers suspected: not supported"):
        _holes_of(model, tmp_path, SynthConfig())
