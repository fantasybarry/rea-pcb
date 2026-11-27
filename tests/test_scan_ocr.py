"""Tests for scan/ocr.py: designators and markings read offline."""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest
from synth import SynthConfig, calibration_for, frame_model, render_scans
from test_scan_parts import _pairs

from rea_pcb.model import Part
from rea_pcb.pcb_model import PcbModel
from rea_pcb.scan.align import Aligned, align
from rea_pcb.scan.copper_img import find_copper
from rea_pcb.scan.holes import find_holes
from rea_pcb.scan.ocr import assign_designators, read_markings, read_text
from rea_pcb.scan.parts_img import FoundPart, find_parts
from rea_pcb.scan.scan_io import load_scans
from rea_pcb.symbols import UNMEASURED, mapping_key


def _parts(a: Aligned) -> tuple[FoundPart, ...]:
    cu = find_copper(a)
    return find_parts(a, cu, find_holes(a, cu), [])


def _drawn(folder: Path, kind: str) -> dict[str, str]:
    text = json.loads((folder / "truth.json").read_text(encoding="utf-8"))["text"]
    return {k.split(":")[1]: v for k, v in text.items() if k.startswith(kind + ":")}


@pytest.fixture(scope="module")
def hl_read(hl_model: PcbModel, hl_aligned: Aligned, hl_scans: Path) -> tuple:
    parts = _parts(hl_aligned)
    hits = read_text(hl_aligned, "top") + read_text(hl_aligned, "bottom")
    by_ref = {
        ref: found for ref, (found, _) in _pairs(parts, frame_model(hl_model, hl_scans)).items()
    }
    return parts, hits, by_ref


def test_printed_designators_go_to_their_parts(
    hl_aligned: Aligned, hl_scans: Path, hl_read: tuple
) -> None:
    parts, hits, by_ref = hl_read
    refs = assign_designators(hl_aligned, parts, hits)
    index = {id(p): i for i, p in enumerate(parts)}
    drawn = _drawn(hl_scans, "designator")
    got = {ref: refs[index[id(f)]] for ref, f in by_ref.items()}
    wrong = {ref: g for ref, g in got.items() if not g[1] and g[0] != ref}
    assert wrong == {}  # a designator that was read is never given to the wrong part
    read = [ref for ref in drawn if got[ref] == (ref, False)]
    # synthetic text reads worse than real silkscreen; real recall is measured in scan Task 11
    assert len(read) >= 0.75 * len(drawn), sorted(set(drawn) - set(read))
    assert len({r for r, _ in refs}) == len(parts)  # every designator unique


def test_markings_are_read_or_asked(hl_aligned: Aligned, hl_scans: Path, hl_read: tuple) -> None:
    parts, _, by_ref = hl_read
    marks = read_markings(hl_aligned, parts)
    index = {id(p): i for i, p in enumerate(parts)}
    drawn = _drawn(hl_scans, "marking")
    exact = 0
    for ref, mark in drawn.items():
        text, score = marks[index[id(by_ref[ref])]]
        if text.split()[:1] == [mark]:
            exact += 1
        else:
            assert score < 0.8, (ref, text, score)  # a misreading must be weak enough to ask
    assert exact >= 0.8 * len(drawn)
    caps = [marks[index[id(f)]][0] for ref, f in by_ref.items() if ref.startswith("C")]
    assert caps and all(t == UNMEASURED for t in caps)


def test_no_silkscreen_designators_are_assigned(hl_model: PcbModel, tmp_path: Path) -> None:
    cfg = SynthConfig(designators=False)
    folder = render_scans(hl_model, tmp_path, cfg)
    a = align(load_scans(folder), calibration_for(cfg))
    parts = _parts(a)
    refs = assign_designators(a, parts, read_text(a, "top") + read_text(a, "bottom"))
    assert all(assigned for _, assigned in refs)
    index = {id(p): i for i, p in enumerate(parts)}
    for ref, (found, _) in _pairs(parts, frame_model(hl_model, folder)).items():
        prefix = ref.rstrip("0123456789")
        if prefix in ("R", "C", "D", "U"):
            assert refs[index[id(found)]][0].rstrip("0123456789") == prefix, ref


def test_unmeasured_is_never_a_mapping_rule() -> None:
    assert mapping_key(Part("C1", UNMEASURED, "0805", ("1", "2"), None, 0, 0)) is None


def test_reading_is_offline(monkeypatch: pytest.MonkeyPatch, hl_aligned: Aligned) -> None:
    def _no_network(*args: object, **kwargs: object) -> object:
        raise OSError("network disabled in this test")

    monkeypatch.setattr(socket, "socket", _no_network)
    assert read_text(hl_aligned, "top")
