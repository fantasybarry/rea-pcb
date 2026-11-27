"""Tests for symbols.py."""

from __future__ import annotations

from pathlib import Path

from conftest import strip_answers

from rea_pcb.board import read_board
from rea_pcb.model import Part
from rea_pcb.symbols import Level, Symbol, choose, load_symbols, mapping_key


def test_hl1111_without_answers(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    syms = load_symbols([], [HL_SCH], tmp_path)
    c = {p.ref: choose(p, syms, {}) for p in strip_answers(read_board(HL_PCB)).parts}
    assert {r for r, x in c.items() if x.level is Level.UNKNOWN} == {"U2", "U3"}
    assert {r for r, x in c.items() if x.level is Level.LIKELY} == {"U1"}
    assert sum(x.level is Level.STRONG for x in c.values()) == 40
    assert c["R1"].symbol is not None and c["R1"].symbol.name == "Res"
    assert c["U44"].symbol is not None and c["U44"].symbol.name == "tde1707bfp"


def test_wrong_pin_set_is_never_offered(tmp_path: Path) -> None:
    sym = Symbol(
        name="CHIP8",
        library=tmp_path / "lib.SchLib",
        units=1,
        pins={str(i): str(i) for i in range(1, 8)},
    )
    p = Part(
        ref="U9",
        comment="CHIP8",
        footprint="SOIC8",
        pads=tuple(str(i) for i in range(1, 9)),
        source_symbol="CHIP8",
        x=0.0,
        y=0.0,
    )
    choice = choose(p, [sym], {"SOIC8|CHIP8": "CHIP8"})
    assert choice.level is Level.UNKNOWN
    assert choice.symbol is None
    assert choice.candidates == ()


def test_saved_choice_wins(tmp_path: Path) -> None:
    sym_a = Symbol(name="SymA", library=tmp_path / "a.SchLib", units=1, pins={"1": "1", "2": "2"})
    sym_b = Symbol(name="SymB", library=tmp_path / "b.SchLib", units=1, pins={"1": "1", "2": "2"})
    p = Part(
        ref="U5",
        comment="FOO 123",
        footprint="SOT23",
        pads=("1", "2"),
        source_symbol="SymA",
        x=0.0,
        y=0.0,
    )
    key = mapping_key(p)
    assert key == "SOT23|FOO"
    choice = choose(p, [sym_a, sym_b], {key: "SymB"})
    assert choice.level is Level.STRONG
    assert choice.symbol == sym_b
    assert "saved" in choice.reason.lower()


def test_damaged_part_has_no_mapping_key() -> None:
    p = Part(
        ref="U2",
        comment="破损 SOT223",
        footprint="U3",
        pads=("1", "2", "3"),
        source_symbol=None,
        x=0.0,
        y=0.0,
    )
    assert mapping_key(p) is None


def test_hidden_pins_count(HL_SCH: Path, tmp_path: Path) -> None:
    syms = load_symbols([], [HL_SCH], tmp_path)
    cd = next(s for s in syms if s.name == "CD4013BCM")
    assert set(cd.pins) == {str(i) for i in range(1, 15)}
    assert cd.units == 2
