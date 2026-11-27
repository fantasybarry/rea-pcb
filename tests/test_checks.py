"""Tests for checks.py (planted faults + clean HL1111_B1)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from rea_pcb.board import read_board
from rea_pcb.checks import check_drawing, check_netlist
from rea_pcb.copper import find_groups
from rea_pcb.layout import LayoutConfig, place
from rea_pcb.names import name_nets
from rea_pcb.routing import route
from rea_pcb.sch_reader import DrawnPin, RawPart, SchView, read_sch
from rea_pcb.sch_writer import Drawing, write
from rea_pcb.symbols import choose, load_symbols


def _clean_hl(hl_pcb: Path, hl_sch: Path, tmp_path: Path):
    b = read_board(hl_pcb)
    g = find_groups(b)
    syms = load_symbols([], [hl_sch], tmp_path / "lib")
    choices = {p.ref: choose(p, syms, {}) for p in b.parts}
    names = name_nets(b, g, choices, {})
    cfg = LayoutConfig()
    placed = place(b, g, choices, names, {}, cfg)
    drawing = route(placed, g, names, cfg)
    out = tmp_path / "clean.SchDoc"
    write(drawing, out)
    view = read_sch([out])
    return b, g, cfg, drawing, view


def test_clean_hl1111_passes_all_checks(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    b, g, cfg, drawing, view = _clean_hl(HL_PCB, HL_SCH, tmp_path)
    assert check_netlist(g, view) == ()
    assert check_drawing(b, view, drawing, cfg) == ()


def test_wire_removed_fault() -> None:
    expected = frozenset({frozenset({("R1", "2"), ("C1", "1")})})
    broken_view = SchView(
        pins=(DrawnPin(("R1", "2"), 10, 10, False), DrawnPin(("C1", "1"), 20, 10, False)),
        parts=(),
        groups=frozenset({frozenset({("R1", "2")}), frozenset({("C1", "1")})}),
        names={},
    )
    errs = check_netlist(expected, broken_view)
    assert errs
    joined = " ".join(errs)
    assert "R1.2" in joined and "C1.1" in joined


def test_wire_joining_two_nets_fault() -> None:
    expected = frozenset(
        {
            frozenset({("R1", "1"), ("C1", "1")}),
            frozenset({("R2", "1"), ("C2", "1")}),
        }
    )
    shorted_view = SchView(
        pins=(),
        parts=(),
        groups=frozenset({frozenset({("R1", "1"), ("C1", "1"), ("R2", "1"), ("C2", "1")})}),
        names={},
    )
    errs = check_netlist(expected, shorted_view)
    assert errs
    joined = " ".join(errs)
    assert "R1.1" in joined and "R2.1" in joined


def test_missing_part_fault(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    b, _, cfg, drawing, view = _clean_hl(HL_PCB, HL_SCH, tmp_path)
    trimmed_view = replace(view, parts=tuple(p for p in view.parts if p.ref != "R1"))
    errs = check_drawing(b, trimmed_view, drawing, cfg)
    assert any("R1" in e for e in errs)


def test_hidden_pin_fault(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    b, _, cfg, drawing, view = _clean_hl(HL_PCB, HL_SCH, tmp_path)
    bad_pins = tuple(
        replace(pin, hidden=True) if pin.key == ("U1", "7") else pin for pin in view.pins
    )
    errs = check_drawing(b, replace(view, pins=bad_pins), drawing, cfg)
    assert any("U1.7" in e for e in errs)


def test_part_outside_sheet_fault(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    b, _, cfg, drawing, view = _clean_hl(HL_PCB, HL_SCH, tmp_path)
    moved_parts = tuple(
        replace(p, x=cfg.sheet[0] + 5000) if p.ref == "R1" else p for p in drawing.parts
    )
    errs = check_drawing(b, view, replace(drawing, parts=moved_parts), cfg)
    assert any("R1" in e for e in errs)


def test_overlapping_texts_fault(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    b, _, cfg, drawing, view = _clean_hl(HL_PCB, HL_SCH, tmp_path)
    p0 = drawing.parts[0]
    p1 = drawing.parts[1]
    colliding = Drawing(
        parts=(p0, replace(p1, x=p0.x, y=p0.y), *drawing.parts[2:]),
        wires=drawing.wires,
        ports=drawing.ports,
        labels=drawing.labels,
        unconnected=drawing.unconnected,
        junctions=drawing.junctions,
    )
    errs = check_drawing(b, view, colliding, cfg)
    assert any(p0.ref in e and p1.ref in e for e in errs)


def test_part_count_one_fault(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    b, _, cfg, drawing, view = _clean_hl(HL_PCB, HL_SCH, tmp_path)
    bad_parts = tuple(
        RawPart(p.ref, p.lib, 1, p.library_path, p.comment, p.x, p.y) if p.ref == "C2" else p
        for p in view.parts
    )
    errs = check_drawing(b, replace(view, parts=bad_parts), drawing, cfg)
    assert any("C2" in e and "PartCount" in e for e in errs)


def test_net_text_over_symbol_fault(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    from rea_pcb.sch_writer import bounds

    b, _, cfg, drawing, view = _clean_hl(HL_PCB, HL_SCH, tmp_path)
    u5 = next(p for p in drawing.parts if p.ref == "U5")
    x1, y1, _, _ = bounds(u5)
    bad = replace(drawing, labels=(*drawing.labels, ("NetX", x1 + 100, y1 + 10, 0)))
    errs = check_drawing(b, view, bad, cfg)
    assert any("NetX" in e and "U5" in e for e in errs)
