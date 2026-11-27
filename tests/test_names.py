"""Tests for names.py."""

from __future__ import annotations

from pathlib import Path

from conftest import strip_answers
from shapely.geometry import box

from rea_pcb.board import read_board
from rea_pcb.copper import find_groups
from rea_pcb.model import Board, Copper, Part
from rea_pcb.names import name_nets
from rea_pcb.symbols import Level, choose, load_symbols


def test_stripped_hl1111_names(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    b = strip_answers(read_board(HL_PCB))
    g = find_groups(b)
    syms = load_symbols([], [HL_SCH], tmp_path)
    choices = {p.ref: choose(p, syms, {}) for p in b.parts}
    named = name_nets(b, g, choices, {})
    assert len(named) == len(g)
    assert len({n.name for n in named}) == len(named)

    largest = max(named, key=lambda n: len(n.group))
    assert len(largest.group) == 42
    assert largest.name == "GND"
    assert largest.level is Level.LIKELY


def test_meaningful_names_kept(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    b = read_board(HL_PCB)
    g = find_groups(b)
    syms = load_symbols([], [HL_SCH], tmp_path)
    choices = {p.ref: choose(p, syms, {}) for p in b.parts}
    named = {n.name: n for n in name_nets(b, g, choices, {})}
    for expected in ("GND", "VCC_5V", "VCC_IN"):
        assert expected in named
        assert named[expected].level is Level.PROVEN


def test_unnamed_is_not_meaningful() -> None:
    p1 = Part("C9", "100nF", "1206", ("1", "2"), None, 0.0, 0.0)
    p2 = Part("R1", "10K", "1206", ("1", "2"), None, 100.0, 0.0)
    b = Board(
        name="unnamed",
        parts=(p1, p2),
        copper=(
            Copper(box(0, 0, 10, 10), frozenset({1}), ("C9", "1"), "UnNamedNet4"),
            Copper(box(5, 0, 15, 10), frozenset({1}), ("R1", "1"), "UnNamedNet4"),
            Copper(box(50, 0, 60, 10), frozenset({1}), ("C9", "2"), "NetC9_2"),
            Copper(box(55, 0, 65, 10), frozenset({1}), ("R1", "2"), "NetC9_2"),
        ),
    )
    g = find_groups(b)
    named = name_nets(b, g, {}, {})
    assert all(n.name != "UnNamedNet4" for n in named)
    assert all(n.reason != "Declared on PCB" for n in named)
