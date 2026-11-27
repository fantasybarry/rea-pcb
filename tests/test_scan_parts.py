"""Tests for scan/parts_img.py: parts with their pads, packages and pin numbers from scans."""

from __future__ import annotations

import math
from pathlib import Path

from synth import Plant, SynthConfig, calibration_for, frame_model, render_scans

from rea_pcb.pcb_model import PartGeom, PcbModel
from rea_pcb.scan.align import Aligned, align
from rea_pcb.scan.copper_img import find_copper
from rea_pcb.scan.holes import find_holes
from rea_pcb.scan.parts_img import FoundPart, find_parts
from rea_pcb.scan.scan_io import load_scans

_TOL = 5.0


def _numbers_by_position(found: FoundPart, truth: PartGeom) -> tuple[str, ...] | None:
    """Truth pad numbers in the found part's pad order, if every pad lines up within _TOL."""
    if len(found.pads) != len(truth.pads):
        return None
    out = []
    for p in found.pads:
        t = min(truth.pads, key=lambda q: math.dist((p.x, p.y), (q.x, q.y)))
        if math.dist((p.x, p.y), (t.x, t.y)) > _TOL:
            return None
        out.append(t.number)
    return tuple(out)


def _pairs(
    parts: tuple[FoundPart, ...], frame: PcbModel
) -> dict[str, tuple[FoundPart, tuple[str, ...]]]:
    out = {}
    for t in frame.parts:
        hits = [(f, n) for f in parts if (n := _numbers_by_position(f, t)) is not None]
        assert len(hits) == 1, (t.ref, len(hits))
        out[t.ref] = hits[0]
    return out


def _found(a: Aligned) -> tuple[FoundPart, ...]:
    cu = find_copper(a)
    return find_parts(a, cu, find_holes(a, cu), [])


def test_hl1111_every_part_with_its_pads(
    hl_model: PcbModel, hl_aligned: Aligned, hl_scans: Path
) -> None:
    parts = _found(hl_aligned)
    assert len(parts) == 43
    _pairs(parts, frame_model(hl_model, hl_scans))


def test_numbers_match_where_given(hl_model: PcbModel, hl_aligned: Aligned, hl_scans: Path) -> None:
    pairs = _pairs(_found(hl_aligned), frame_model(hl_model, hl_scans))
    for ref, (found, truth) in pairs.items():
        if ref in ("J1", "J3") or found.package.startswith("UNKNOWN"):
            assert found.numbers is None, ref  # both sides, or no known package: a person numbers
        elif len(found.pads) >= 3 or ref.startswith("D"):
            assert found.numbers == truth, (ref, found.package)
    assert pairs["U5"][0].package == "SOP8" and pairs["U3"][0].package == "SOT223"
    assert pairs["D1"][0].pin1_seen


def test_no_dot_no_numbers(hl_model: PcbModel, tmp_path: Path) -> None:
    cfg = SynthConfig(pin1_dots=False)
    folder = render_scans(hl_model, tmp_path, cfg)
    pairs = _pairs(
        _found(align(load_scans(folder), calibration_for(cfg))), frame_model(hl_model, folder)
    )
    for ref in ("U1", "U5", "U44"):
        assert pairs[ref][0].numbers is None, ref
    for ref in ("U2", "U3"):
        assert pairs[ref][0].numbers == pairs[ref][1], ref


def test_solder_bridge_is_split_and_reported(hl_model: PcbModel, tmp_path: Path) -> None:
    u5 = next(p for p in hl_model.parts if p.ref == "U5")
    one, two = (next(p for p in u5.pads if p.number == n) for n in ("1", "2"))
    cfg = SynthConfig(
        plants=(Plant("bridge", "bottom", ((one.x, one.y), (two.x, two.y)), width=12),)
    )
    folder = render_scans(hl_model, tmp_path, cfg)
    pairs = _pairs(
        _found(align(load_scans(folder), calibration_for(cfg))), frame_model(hl_model, folder)
    )
    found, truth = pairs["U5"]
    assert len(found.pads) == 8
    assert [({truth[i], truth[j]}, on) for i, j, _, on in found.bridges] == [({"1", "2"}, "bottom")]
