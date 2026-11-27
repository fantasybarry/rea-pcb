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
