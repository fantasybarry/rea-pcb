"""Tests for scan/packages.py: package names and pin numbers from pad patterns."""

from __future__ import annotations

import math

import pytest

from rea_pcb.pcb_model import PartGeom, PcbModel
from rea_pcb.scan.packages import (
    CATHODE_PAD,
    Footprint,
    PadBlob,
    classify,
    match_footprints,
    number_pads,
)


def _blobs(part: PartGeom) -> list[PadBlob]:
    return [PadBlob(p.x, p.y, p.w, p.h, p.rotation, p.side) for p in part.pads]


def _part(model: PcbModel, ref: str) -> PartGeom:
    return next(p for p in model.parts if p.ref == ref)


@pytest.mark.parametrize(
    ("ref", "package"),
    [
        ("U3", "SOT223"),
        ("U5", "SOP8"),
        ("U1", "SOP14"),
        ("C17", "1206"),
        ("C20", "1210"),
        ("D1", "MELF"),
        ("D2", "SOD123"),
        ("D3", "MINIMELF"),
        ("D5", "SMB"),
        ("J3", "UNKNOWN_4PAD"),
    ],
)
def test_classify_hl1111(hl_model: PcbModel, ref: str, package: str) -> None:
    assert classify(_blobs(_part(hl_model, ref))) == package


@pytest.mark.parametrize("turn", [0.0, 33.0, 90.0])
def test_classify_ignores_board_rotation(hl_model: PcbModel, turn: float) -> None:
    part = _part(hl_model, "U5")
    a = math.radians(turn)
    turned = [
        PadBlob(
            p.x * math.cos(a) - p.y * math.sin(a),
            p.x * math.sin(a) + p.y * math.cos(a),
            p.w,
            p.h,
            p.angle + turn,
            p.side,
        )
        for p in _blobs(part)
    ]
    assert classify(turned) == "SOP8"


@pytest.mark.parametrize("ref", ["U5", "U1", "U44"])
def test_numbers_from_pin1(hl_model: PcbModel, ref: str) -> None:
    part = _part(hl_model, ref)
    blobs = _blobs(part)
    one = next(p for p in part.pads if p.number == "1")
    numbers = number_pads(blobs, classify(blobs), (one.x, one.y), part.side)
    assert numbers == tuple(p.number for p in part.pads)


def test_sot223_needs_no_mark(hl_model: PcbModel) -> None:
    for ref in ("U2", "U3"):
        part = _part(hl_model, ref)
        blobs = _blobs(part)
        assert number_pads(blobs, "SOT223", None, part.side) == tuple(p.number for p in part.pads)


def test_ic_without_mark_has_no_numbers(hl_model: PcbModel) -> None:
    part = _part(hl_model, "U5")
    assert number_pads(_blobs(part), "SOP8", None, part.side) is None


def test_band_marks_the_cathode(hl_model: PcbModel) -> None:
    part = _part(hl_model, "D1")
    blobs = _blobs(part)
    cathode = next(i for i, p in enumerate(part.pads) if p.number == CATHODE_PAD)
    near = blobs[cathode]
    numbers = number_pads(blobs, "MELF", (near.x, near.y), part.side)
    assert numbers is not None and numbers[cathode] == CATHODE_PAD
    assert set(numbers) == {"1", "2"}


def test_two_pad_passive_without_mark_is_numbered(hl_model: PcbModel) -> None:
    blobs = _blobs(_part(hl_model, "C17"))
    assert set(number_pads(blobs, "1206", None, "top") or ()) == {"1", "2"}


def _as_library(part: PartGeom) -> Footprint:
    """The part's pads back in its own unrotated top view, as a .PcbLib would store them."""
    a = math.radians(-part.rotation)
    out = []
    for p in part.pads:
        dx, dy = p.x - part.x, p.y - part.y
        if part.side == "bottom":
            dx = -dx
        out.append(
            (p.number, dx * math.cos(a) - dy * math.sin(a), dx * math.sin(a) + dy * math.cos(a))
        )
    return Footprint("TEAM_SOP8", tuple(out))


def test_library_footprint_wins(hl_model: PcbModel) -> None:
    part = _part(hl_model, "U5")
    lib = _as_library(part)
    blobs = _blobs(part)
    one = next(p for p in part.pads if p.number == "1")
    truth = tuple(p.number for p in part.pads)
    assert match_footprints(blobs, [lib], part.side, (one.x, one.y)) == ("TEAM_SOP8", truth)
    assert match_footprints(blobs, [lib], part.side, None) == ("TEAM_SOP8", None)
    assert match_footprints(blobs[:-1], [lib], part.side, None) is None


def test_asymmetric_library_footprint_needs_no_mark(hl_model: PcbModel) -> None:
    part = _part(hl_model, "U3")
    lib = _as_library(part)
    assert match_footprints(_blobs(part), [lib], part.side, None) == (
        "TEAM_SOP8",
        tuple(p.number for p in part.pads),
    )
