"""Tests for pcb_model.py: PcbModel read from, and written to, a .PcbDoc."""

from __future__ import annotations

from pathlib import Path

import pytest
from altium_monkey import AltiumPcbDoc

from rea_pcb.board import read_board
from rea_pcb.copper import find_groups
from rea_pcb.model import BoardError
from rea_pcb.pcb_model import board_from_model, model_from_pcbdoc, write_pcb


def test_round_trip_keeps_the_netlist(HL_PCB: Path, tmp_path: Path) -> None:
    out = tmp_path / "rt.PcbDoc"
    write_pcb(model_from_pcbdoc(HL_PCB), out)
    assert find_groups(read_board(out)) == find_groups(read_board(HL_PCB))


def test_round_trip_keeps_parts(HL_PCB: Path, tmp_path: Path) -> None:
    out = tmp_path / "rt.PcbDoc"
    write_pcb(model_from_pcbdoc(HL_PCB), out)

    def summary(path: Path) -> set[tuple[str, str, str, frozenset[str]]]:
        return {(p.ref, p.comment, p.footprint, frozenset(p.pads)) for p in read_board(path).parts}

    assert summary(out) == summary(HL_PCB)
    assert next(p for p in read_board(out).parts if p.ref == "C7").comment == "破损"


def test_model_counts(HL_PCB: Path) -> None:
    m = model_from_pcbdoc(HL_PCB)
    assert len(m.parts) == 43
    assert sum(len(p.pads) for p in m.parts) == 123
    assert len(m.vias) == 29
    assert m.outline.area > 0
    assert set(m.copper) == {"top", "bottom"}


def test_board_from_model(HL_PCB: Path) -> None:
    assert find_groups(board_from_model(model_from_pcbdoc(HL_PCB))) == find_groups(
        read_board(HL_PCB)
    )


def test_bottom_part_side(HL_PCB: Path) -> None:
    doc = AltiumPcbDoc.from_file(str(HL_PCB))
    want = {c.designator.strip(): c.layer.lower() for c in doc.components}
    assert {p.ref: p.side for p in model_from_pcbdoc(HL_PCB).parts} == want
    bottom = next(p for p in model_from_pcbdoc(HL_PCB).parts if p.side == "bottom")
    assert all(pad.side == "bottom" for pad in bottom.pads)


def test_inner_layer_copper_is_refused(tmp_path: Path) -> None:
    doc = AltiumPcbDoc()
    doc.set_outline_vertices_mils([(0, 0), (1000, 0), (1000, 1000), (0, 1000)])
    doc.add_track((100, 100), (900, 100), width_mils=10, layer="MID1")
    f = tmp_path / "four.PcbDoc"
    doc.save(f)
    with pytest.raises(BoardError, match="only 1-2 layer boards"):
        model_from_pcbdoc(f)
