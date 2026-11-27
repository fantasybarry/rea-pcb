"""Tests for copper.py."""

from __future__ import annotations

from pathlib import Path

from conftest import strip_answers
from shapely.geometry import Polygon, box

from rea_pcb.board import read_board
from rea_pcb.copper import declared_groups, find_groups, split_pads
from rea_pcb.model import Board, Copper, Part


def _part(ref: str, *pads: str) -> Part:
    return Part(ref=ref, comment="", footprint="", pads=pads, source_symbol=None, x=0.0, y=0.0)


def test_hl1111_from_copper_only(HL_PCB: Path) -> None:
    b = read_board(HL_PCB)
    g = find_groups(strip_answers(b))
    assert len(g) == 23
    assert g == declared_groups(b)
    unconnected = {
        frozenset({k})
        for k in [("U1", "1"), ("U1", "12"), ("U1", "13"), ("U44", "1"), ("U5", "1")]
    }
    assert unconnected <= g


def test_crossing_tracks_on_different_layers_stay_apart() -> None:
    b = Board(
        name="cross",
        parts=(_part("A", "1"), _part("B", "1")),
        copper=(
            Copper(shape=box(0, 0, 10, 10), layers=frozenset({1}), pad=("A", "1"), net=None),
            Copper(shape=box(0, 4, 30, 6), layers=frozenset({1}), pad=None, net=None),
            Copper(shape=box(14, -10, 16, 20), layers=frozenset({32}), pad=None, net=None),
            Copper(shape=box(10, 15, 20, 25), layers=frozenset({32}), pad=("B", "1"), net=None),
        ),
    )
    g = find_groups(b)
    assert g == frozenset({frozenset({("A", "1")}), frozenset({("B", "1")})})


def test_via_joins_layers() -> None:
    b = Board(
        name="via",
        parts=(_part("A", "1"), _part("B", "1")),
        copper=(
            Copper(shape=box(0, 0, 10, 10), layers=frozenset({1}), pad=("A", "1"), net=None),
            Copper(shape=box(0, 4, 30, 6), layers=frozenset({1}), pad=None, net=None),
            Copper(shape=box(14, -10, 16, 20), layers=frozenset({32}), pad=None, net=None),
            Copper(shape=box(10, 15, 20, 25), layers=frozenset({32}), pad=("B", "1"), net=None),
            Copper(
                shape=box(13, 3, 17, 7),
                layers=frozenset(range(1, 33)),
                pad=None,
                net=None,
            ),
        ),
    )
    g = find_groups(b)
    assert g == frozenset({frozenset({("A", "1"), ("B", "1")})})


def test_pad_inside_region_hole_is_not_connected() -> None:
    region = Polygon(
        [(0, 0), (100, 0), (100, 100), (0, 100)],
        [[(30, 30), (70, 30), (70, 70), (30, 70)]],
    )
    b = Board(
        name="hole",
        parts=(_part("A", "1"), _part("B", "1")),
        copper=(
            Copper(shape=region, layers=frozenset({1}), pad=None, net=None),
            Copper(shape=box(5, 5, 15, 15), layers=frozenset({1}), pad=("A", "1"), net=None),
            Copper(shape=box(45, 45, 55, 55), layers=frozenset({1}), pad=("B", "1"), net=None),
        ),
    )
    g = find_groups(b)
    assert g == frozenset({frozenset({("A", "1")}), frozenset({("B", "1")})})


def test_same_number_pads_joined_count_once() -> None:
    b = Board(
        name="joined",
        parts=(_part("U1", "9"), _part("R1", "1")),
        copper=(
            Copper(shape=box(0, 0, 10, 10), layers=frozenset({1}), pad=("U1", "9"), net=None),
            Copper(shape=box(20, 0, 30, 10), layers=frozenset({1}), pad=("U1", "9"), net=None),
            Copper(shape=box(5, 4, 25, 6), layers=frozenset({1}), pad=None, net=None),
            Copper(shape=box(25, 0, 35, 10), layers=frozenset({1}), pad=("R1", "1"), net=None),
        ),
    )
    assert find_groups(b) == frozenset({frozenset({("U1", "9"), ("R1", "1")})})
    assert split_pads(b) == frozenset()


def test_same_number_pads_apart_are_reported() -> None:
    b = Board(
        name="split",
        parts=(_part("U1", "9"), _part("R1", "1"), _part("R2", "1")),
        copper=(
            Copper(shape=box(0, 0, 10, 10), layers=frozenset({1}), pad=("U1", "9"), net=None),
            Copper(shape=box(5, 0, 15, 10), layers=frozenset({1}), pad=("R1", "1"), net=None),
            Copper(shape=box(10, 0, 20, 10), layers=frozenset({1}), pad=("R2", "1"), net=None),
            Copper(shape=box(100, 0, 110, 10), layers=frozenset({1}), pad=("U1", "9"), net=None),
        ),
    )
    assert split_pads(b) == frozenset({("U1", "9")})
    g = find_groups(b)
    assert g == frozenset({frozenset({("U1", "9"), ("R1", "1"), ("R2", "1")})})


def test_bg0249_inner_layers_and_regions(BG0249: Path) -> None:
    b = read_board(BG0249)
    assert find_groups(strip_answers(b)) == declared_groups(b)
