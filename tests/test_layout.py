"""Tests for layout.py."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from rea_pcb.board import read_board
from rea_pcb.copper import find_groups
from rea_pcb.layout import LayoutConfig, place, text_box
from rea_pcb.names import name_nets
from rea_pcb.sch_writer import bounds
from rea_pcb.symbols import choose, load_symbols


def _boxes_intersect(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _hl_layout(
    hl_pcb: Path,
    hl_sch: Path,
    tmp_path: Path,
    moves: dict[str, tuple[int, int]] | None = None,
):
    b = read_board(hl_pcb)
    g = find_groups(b)
    syms = load_symbols([], [hl_sch], tmp_path / "lib")
    choices = {p.ref: choose(p, syms, {}) for p in b.parts}
    names = name_nets(b, g, choices, {})
    cfg = LayoutConfig()
    placed = place(b, g, choices, names, moves or {}, cfg)
    return b, g, choices, names, cfg, placed


def test_no_overlap(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    _, _, _, _, cfg, placed = _hl_layout(HL_PCB, HL_SCH, tmp_path)
    rects: list[tuple[str, tuple[int, int, int, int]]] = []
    for p in placed:
        rects.append((f"{p.ref}#u{p.unit}:body", bounds(p)))
        rects.append((f"{p.ref}#u{p.unit}:text", text_box(p, cfg)))
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            assert not _boxes_intersect(rects[i][1], rects[j][1]), (
                f"Overlap between {rects[i]} and {rects[j]}"
            )


def test_connectors_at_edges(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    _, _, _, _, cfg, placed = _hl_layout(HL_PCB, HL_SCH, tmp_path)
    by_ref = {p.ref: p for p in placed}
    sheet_w = cfg.sheet[0]
    for conn in ("J1", "J3", "NC1"):
        bx1, _, bx2, _ = bounds(by_ref[conn])
        cx = (bx1 + bx2) / 2
        dist_to_edge = min(cx, sheet_w - cx)
        assert dist_to_edge < sheet_w * 0.2, f"{conn} not near edge (cx={cx})"


def test_matching_blocks(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    _, _, _, _, _, placed = _hl_layout(HL_PCB, HL_SCH, tmp_path)
    by_ref = {p.ref: p for p in placed}
    u5 = by_ref["U5"]
    u44 = by_ref["U44"]

    u5_offsets: dict[tuple[int, int], list[str]] = defaultdict(list)
    for p in placed:
        if p.ref != "U5":
            u5_offsets[(p.x - u5.x, p.y - u5.y)].append(p.ref)

    matches = 0
    for p in placed:
        if p.ref in ("U44", "U5"):
            continue
        off = (p.x - u44.x, p.y - u44.y)
        if off in u5_offsets and p.ref not in u5_offsets[off]:
            matches += 1
    assert matches >= 8, f"Expected >= 8 matched children between U5 and U44, got {matches}"


def test_decaps_grouped(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    _, _, _, _, _, placed = _hl_layout(HL_PCB, HL_SCH, tmp_path)
    by_ref = {p.ref: p for p in placed}
    ys = {by_ref[ref].y for ref in ("C2", "C3", "C14", "C17", "C20", "C21")}
    assert len(ys) == 1, f"Decoupling caps not in one row: {ys}"


def test_move_shifts_only_that_block(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    _, _, _, _, _, base = _hl_layout(HL_PCB, HL_SCH, tmp_path / "a")
    _, _, _, _, _, moved = _hl_layout(HL_PCB, HL_SCH, tmp_path / "b", moves={"U5": (300, -200)})

    base_map = {(p.ref, p.unit): (p.x, p.y) for p in base}
    moved_map = {(p.ref, p.unit): (p.x, p.y) for p in moved}

    shifted = {k for k in base_map if moved_map[k] != base_map[k]}
    assert ("U5", 1) in shifted
    assert ("U44", 1) not in shifted
    assert ("J1", 1) not in shifted
    for k in shifted:
        assert (moved_map[k][0] - base_map[k][0], moved_map[k][1] - base_map[k][1]) == (300, -200)
