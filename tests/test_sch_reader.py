"""Tests for sch_reader.py."""

from __future__ import annotations

from pathlib import Path

from rea_pcb import sch_reader
from rea_pcb.board import read_board
from rea_pcb.copper import declared_groups
from rea_pcb.sch_reader import read_sch


def test_matches_altium_made_file(HL_SCH: Path, HL_PCB: Path) -> None:
    v = read_sch([HL_SCH])
    sch_multi = {g for g in v.groups if len(g) > 1}
    pcb_multi = {g for g in declared_groups(read_board(HL_PCB)) if len(g) > 1}
    assert sch_multi == pcb_multi
    assert len(sch_multi) == 18
    assert v.names[next(g for g in v.groups if ("U1", "7") in g)] == "GND"


def test_part_counts_are_altium_style(HL_SCH: Path) -> None:
    c = {p.lib: p.part_count for p in read_sch([HL_SCH]).parts}
    assert c["Cap"] == 2 and c["CD4013BCM"] == 3


def test_does_not_import_altium_monkey() -> None:
    assert "altium_monkey" not in Path(sch_reader.__file__).read_text()


def test_wire_end_on_wire_middle_joins(HL_SCH: Path, tmp_path: Path) -> None:
    """Altium joins a wire whose end lands mid-wire (a T), even with no junction record."""
    from rea_pcb.sch_writer import Drawing, Placed, pin_points, write
    from rea_pcb.symbols import load_symbols

    syms = {s.name: s for s in load_symbols([], [HL_SCH], tmp_path / "lib")}
    r1 = Placed("R1", 1, syms["Res"], ("1", "2"), "10K", 2000, 3000, 0)
    c1 = Placed("C1", 1, syms["Cap"], ("1", "2"), "1nF", 3000, 1000, 0)
    r2, c1p = pin_points(r1)["2"], pin_points(c1)["1"]
    assert r2[0] < c1p[0]
    run = (r2, (c1p[0] + 1000, r2[1]))  # passes over c1p's column
    tee = (c1p, (c1p[0], r2[1]))  # ends in the middle of `run`
    out = tmp_path / "tee.SchDoc"
    write(Drawing((r1, c1), (run, tee), (), (), (), ()), out)
    assert frozenset({("R1", "2"), ("C1", "1")}) in read_sch([out]).groups
