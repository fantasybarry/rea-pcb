"""Tests for multi-sheet splitting (Task 10)."""

from __future__ import annotations

import json
from pathlib import Path

from shapely.geometry import box

from rea_pcb.board import read_board
from rea_pcb.copper import find_groups
from rea_pcb.layout import LayoutConfig, place_sheets
from rea_pcb.model import Board, Copper, Part
from rea_pcb.names import name_nets
from rea_pcb.pipeline import generate
from rea_pcb.report import Answers
from rea_pcb.sch_reader import read_sch
from rea_pcb.symbols import choose, load_symbols


def _synthetic_150_part_board() -> Board:
    """Build a 150-part board: 30 3-pin anchors, each with 4 2-pin resistor children."""
    parts: list[Part] = []
    copper: list[Copper] = []
    # Shared GND bus spanning all blocks across the board.
    copper.append(Copper(box(0, 0, 50000, 10), frozenset({1}), None, "GND"))

    for b in range(30):
        bx = b * 1000
        u_ref = f"U{b + 1}"
        parts.append(Part(u_ref, "IC", "SOT23", ("1", "2", "3"), None, float(bx), 100.0))
        # Pin 1 on GND bus, Pin 2 to children, Pin 3 chained to next block's child.
        copper.append(Copper(box(bx, 0, bx + 10, 10), frozenset({1}), (u_ref, "1"), "GND"))
        net_local_y = 200
        copper.append(
            Copper(box(bx, net_local_y, bx + 400, net_local_y + 10), frozenset({1}), None, None)
        )
        copper.append(
            Copper(
                box(bx, net_local_y, bx + 10, net_local_y + 10),
                frozenset({1}),
                (u_ref, "2"),
                None,
            )
        )
        # Cross-block signal from U{b}.3 to U{b+1}'s first resistor pin 2.
        cross_y = 400 + b * 20
        copper.append(
            Copper(box(bx, cross_y, bx + 1200, cross_y + 10), frozenset({1}), None, None)
        )
        copper.append(
            Copper(box(bx, cross_y, bx + 10, cross_y + 10), frozenset({1}), (u_ref, "3"), None)
        )

        for k in range(4):
            r_ref = f"R{b * 4 + k + 1}"
            rx = bx + (k + 1) * 50
            parts.append(Part(r_ref, "10K", "0603", ("1", "2"), None, float(rx), 200.0))
            copper.append(
                Copper(
                    box(rx, net_local_y, rx + 10, net_local_y + 10),
                    frozenset({1}),
                    (r_ref, "1"),
                    None,
                )
            )
            if k == 0 and b > 0:
                prev_y = 400 + (b - 1) * 20
                copper.append(
                    Copper(
                        box(bx + 100, prev_y, bx + 110, prev_y + 10),
                        frozenset({1}),
                        (r_ref, "2"),
                        None,
                    )
                )
            else:
                copper.append(
                    Copper(box(rx, 0, rx + 10, 10), frozenset({1}), (r_ref, "2"), "GND")
                )

    assert len(parts) == 150
    return Board("BIG150", tuple(parts), tuple(copper))


def test_43_parts_uses_one_file(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    b = read_board(HL_PCB)
    syms = load_symbols([], [HL_SCH], tmp_path / "lib")
    out = tmp_path / "out"
    rep = generate(b, syms, {}, Answers(), out, LayoutConfig())
    assert rep.ok
    assert sorted(p.name for p in out.glob("*.SchDoc")) == ["HL1111_B1.SchDoc"]


def test_150_part_board_splits_into_two_sheets(tmp_path: Path) -> None:
    b = _synthetic_150_part_board()
    out = tmp_path / "out"
    cfg = LayoutConfig(sheet=(18000, 14000))
    rep = generate(b, (), {}, Answers(), out, cfg)
    assert rep.ok, f"Checks failed: {rep.checks}"
    sch_files = sorted(out.glob("*.SchDoc"))
    assert [p.name for p in sch_files] == ["BIG150_1.SchDoc", "BIG150_2.SchDoc"]
    assert sorted(p.name for p in out.glob("*.svg")) == ["BIG150_1.svg", "BIG150_2.svg"]
    rep_json = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert any("global net" in note.lower() for note in rep_json.get("notes", []))


def test_150_part_netlist_survives_across_sheets(tmp_path: Path) -> None:
    b = _synthetic_150_part_board()
    out = tmp_path / "out"
    cfg = LayoutConfig(sheet=(18000, 14000))
    rep = generate(b, (), {}, Answers(), out, cfg)
    assert rep.ok, f"Checks failed: {rep.checks}"
    sch_files = sorted(out.glob("*.SchDoc"))
    view = read_sch(sch_files)
    assert view.groups == find_groups(b)


def test_no_block_split_across_sheets() -> None:
    b = _synthetic_150_part_board()
    g = find_groups(b)
    choices = {p.ref: choose(p, (), {}) for p in b.parts}
    names = name_nets(b, g, choices, {})
    sheets = place_sheets(b, g, choices, names, {}, LayoutConfig(sheet=(18000, 14000)))
    assert len(sheets) == 2
    assert all(len(s) <= 100 for s in sheets)

    ref_to_sheet = {p.ref: idx for idx, s in enumerate(sheets) for p in s}
    # Every anchor U{b+1} and its 4 resistors R{4b+1..4b+4} must live on the same sheet.
    for idx in range(30):
        u_sheet = ref_to_sheet[f"U{idx + 1}"]
        for k in range(4):
            assert ref_to_sheet[f"R{idx * 4 + k + 1}"] == u_sheet
