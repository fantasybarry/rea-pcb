"""Tests for findings.py."""

from __future__ import annotations

from pathlib import Path

from shapely.geometry import box

from rea_pcb.board import read_board
from rea_pcb.copper import find_groups
from rea_pcb.findings import find_findings
from rea_pcb.model import Board, Copper, Part


def test_hl1111_warnings(HL_PCB: Path) -> None:
    b = read_board(HL_PCB)
    w = find_findings(b, find_groups(b))
    assert ("D4",) in [x.refs for x in w if x.kind == "both_pins_one_net"]
    assert [x.refs for x in w if x.kind == "value_code"] == [("R2",)]
    assert {x.refs[0] for x in w if x.kind == "damaged"} == {"C5", "C7", "D2", "D3", "U2"}


def test_split_pad_and_net_mismatch_kinds() -> None:
    parts = (
        Part("U1", "IC", "QFN", ("1", "9"), None, 0.0, 0.0),
        Part("R1", "10K", "0603", ("1", "2"), None, 50.0, 0.0),
    )
    copper = (
        # U1.9 split across two disconnected copper islands, and R1.1 declared on wrong net.
        Copper(box(0, 0, 10, 10), frozenset({1}), ("U1", "9"), "GND"),
        Copper(box(5, 0, 15, 10), frozenset({1}), ("R1", "1"), "VCC"),
        Copper(box(100, 0, 110, 10), frozenset({1}), ("U1", "9"), "GND"),
        Copper(box(200, 0, 210, 10), frozenset({1}), ("U1", "1"), "SIG"),
        Copper(box(250, 0, 260, 10), frozenset({1}), ("R1", "2"), "SIG"),
    )
    b = Board("synthetic", parts, copper)
    w = find_findings(b, find_groups(b))
    kinds = {x.kind for x in w}
    assert "split_pad" in kinds
    assert "copper_differs" in kinds
