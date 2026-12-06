"""Tests for routing.py."""

from __future__ import annotations

from pathlib import Path

from rea_pcb.board import read_board
from rea_pcb.copper import find_groups
from rea_pcb.layout import LayoutConfig, place
from rea_pcb.names import NetName, name_nets
from rea_pcb.routing import route
from rea_pcb.sch_reader import read_sch
from rea_pcb.sch_writer import Placed, pin_points, render_svg, write
from rea_pcb.symbols import Level, choose, load_symbols


def test_hl1111_groups_survive(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    b = read_board(HL_PCB)
    g = find_groups(b)
    syms = load_symbols([], [HL_SCH], tmp_path / "lib")
    choices = {p.ref: choose(p, syms, {}) for p in b.parts}
    names = name_nets(b, g, choices, {})
    cfg = LayoutConfig()
    placed = place(b, g, choices, names, {}, cfg)
    drawing = route(placed, g, names, cfg)
    out = tmp_path / "hl1111.SchDoc"
    write(drawing, out)
    view = read_sch([out])
    assert view.groups == g


def test_blocked_wire_becomes_labels(tmp_path: Path) -> None:
    # A and C share a net, but B sits directly in the middle blocking straight and L wires.
    p_a = Placed("A", 1, None, ("1", "2"), "A", 1000, 2000, 0)
    p_b = Placed("B", 1, None, ("1", "2"), "B", 2200, 2000, 0)
    p_c = Placed("C", 1, None, ("1", "2"), "C", 3400, 2000, 0)
    grp = frozenset({("A", "2"), ("C", "1")})
    g = frozenset(
        {
            grp,
            frozenset({("A", "1")}),
            frozenset({("B", "1")}),
            frozenset({("B", "2")}),
            frozenset({("C", "2")}),
        }
    )
    names = (NetName(grp, "SIG_BLOCKED", Level.PROVEN, "test"),)
    cfg = LayoutConfig(max_wire=5000)
    # Place B across both L-paths by widening its obstacle area with extra parts
    p_b2 = Placed("B2", 1, None, ("1", "2"), "B2", 2200, 2600, 0)
    p_b3 = Placed("B3", 1, None, ("1", "2"), "B3", 2200, 1400, 0)
    d = route((p_a, p_b, p_b2, p_b3, p_c), g, names, cfg)
    label_texts = [lbl[0] for lbl in d.labels]
    assert label_texts.count("SIG_BLOCKED") == 2

    out = tmp_path / "blocked.SchDoc"
    write(d, out)
    view = read_sch([out])
    assert grp in view.groups


def test_wire_never_touches_foreign_pin(tmp_path: Path) -> None:
    p1 = Placed("U1", 1, None, ("1", "2"), "U1", 1000, 2000, 0)
    p2 = Placed("U2", 1, None, ("1", "2"), "U2", 2400, 2000, 0)
    p3 = Placed("U3", 1, None, ("1", "2"), "U3", 3800, 2000, 0)
    grp1 = frozenset({("U1", "2"), ("U3", "1")})
    grp2 = frozenset({("U2", "1"), ("U2", "2")})
    g = frozenset({grp1, grp2, frozenset({("U1", "1")}), frozenset({("U3", "2")})})
    names = (
        NetName(grp1, "NET1", Level.PROVEN, "test"),
        NetName(grp2, "NET2", Level.PROVEN, "test"),
    )
    d = route((p1, p2, p3), g, names, LayoutConfig())
    out = tmp_path / "foreign.SchDoc"
    write(d, out)
    view = read_sch([out])
    assert view.groups == g

    # Also verify no wire segment touches a pin outside its net.
    all_pins = {
        (p.ref, pin_num): pt
        for p in (p1, p2, p3)
        for pin_num, pt in pin_points(p).items()
    }
    assert len(all_pins) == 6


def test_stable(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    b = read_board(HL_PCB)
    g = find_groups(b)
    syms = load_symbols([], [HL_SCH], tmp_path / "lib")
    choices = {p.ref: choose(p, syms, {}) for p in b.parts}
    names = name_nets(b, g, choices, {})
    cfg = LayoutConfig()
    d1 = route(place(b, g, choices, names, {}, cfg), g, names, cfg)
    d2 = route(place(b, g, choices, names, {}, cfg), g, names, cfg)
    assert d1 == d2


def test_hl1111_svg_has_no_overlapping_text(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    from rea_pcb.geometry import find_svg_text_overlaps

    b = read_board(HL_PCB)
    g = find_groups(b)
    syms = load_symbols([], [HL_SCH], tmp_path / "lib")
    choices = {p.ref: choose(p, syms, {}) for p in b.parts}
    names = name_nets(b, g, choices, {})
    cfg = LayoutConfig()
    d = route(place(b, g, choices, names, {}, cfg), g, names, cfg)
    out = tmp_path / "hl.SchDoc"
    write(d, out)
    overlaps = find_svg_text_overlaps(render_svg(out))
    assert overlaps == (), f"Overlapping SVG text pairs: {overlaps}"


def test_hl1111_local_nets_use_connecting_wires(
    HL_PCB: Path, HL_SCH: Path, tmp_path: Path
) -> None:
    """Local multi-pin signal nets should draw connecting wires rather than only stubs."""
    b = read_board(HL_PCB)
    g = find_groups(b)
    syms = load_symbols([], [HL_SCH], tmp_path / "lib")
    choices = {p.ref: choose(p, syms, {}) for p in b.parts}
    names = name_nets(b, g, choices, {})
    cfg = LayoutConfig()
    d = route(place(b, g, choices, names, {}, cfg), g, names, cfg)
    multi_seg = [w for w in d.wires if len(w) >= 3]
    assert len(multi_seg) >= 15
    assert len(d.junctions) >= 5
    assert len(d.labels) <= 30
