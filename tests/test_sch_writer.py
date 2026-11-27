"""Tests for sch_writer.py (verified exclusively via independent sch_reader)."""

from __future__ import annotations

from pathlib import Path

from rea_pcb.sch_reader import read_sch
from rea_pcb.sch_writer import Drawing, Placed, pin_points, render_svg, write
from rea_pcb.symbols import Symbol, load_symbols


def _sym(syms: tuple[Symbol, ...], name: str) -> Symbol:
    return next(s for s in syms if s.name == name)


def test_wire_joins_two_parts(HL_SCH: Path, tmp_path: Path) -> None:
    syms = load_symbols([], [HL_SCH], tmp_path / "lib")
    r1 = Placed("R1", 1, _sym(syms, "Res"), ("1", "2"), "10K", 2000, 3000, 0)
    c1 = Placed("C1", 1, _sym(syms, "Cap"), ("1", "2"), "100nF", 3000, 3000, 0)
    p_r2 = pin_points(r1)["2"]
    p_c1 = pin_points(c1)["1"]
    mid = (p_c1[0], p_r2[1])
    out = tmp_path / "wire.SchDoc"
    write(Drawing((r1, c1), ((p_r2, mid, p_c1),), (), (), (), ()), out)
    view = read_sch([out])
    assert frozenset({("R1", "2"), ("C1", "1")}) in view.groups


def test_port_names_the_net(HL_SCH: Path, tmp_path: Path) -> None:
    syms = load_symbols([], [HL_SCH], tmp_path / "lib")
    c1 = Placed("C1", 1, _sym(syms, "Cap"), ("1", "2"), "100nF", 2000, 3000, 0)
    p_c2 = pin_points(c1)["2"]
    out = tmp_path / "port.SchDoc"
    write(Drawing((c1,), (), (("GND", p_c2[0], p_c2[1], 3),), (), (), ()), out)
    view = read_sch([out])
    grp = next(g for g in view.groups if ("C1", "2") in g)
    assert view.names[grp] == "GND"


def test_altium_style_records(HL_SCH: Path, tmp_path: Path) -> None:
    syms = load_symbols([], [HL_SCH], tmp_path / "lib")
    c1 = Placed("C1", 1, _sym(syms, "Cap"), ("1", "2"), "10nF", 2000, 3000, 0)
    u1a = Placed(
        "U1",
        1,
        _sym(syms, "CD4013BCM"),
        tuple(str(i) for i in range(1, 15)),
        "CD4013",
        4000,
        3000,
        0,
    )
    out = tmp_path / "style.SchDoc"
    write(Drawing((c1, u1a), (), (), (), (), ()), out)
    view = read_sch([out])
    by_lib = {p.lib: p for p in view.parts}
    assert by_lib["Cap"].part_count == 2
    assert by_lib["CD4013BCM"].part_count == 3
    assert all(p.library_path == "*" for p in view.parts)


def test_hidden_pin_is_drawn_and_connected(HL_SCH: Path, tmp_path: Path) -> None:
    syms = load_symbols([], [HL_SCH], tmp_path / "lib")
    cd = _sym(syms, "CD4013BCM")
    pads = tuple(str(i) for i in range(1, 15))
    u1a = Placed("U1", 1, cd, pads, "CD4013", 2000, 3000, 0)
    u1b = Placed("U1", 2, cd, pads, "CD4013", 5000, 3000, 0)
    c1 = Placed("C1", 1, _sym(syms, "Cap"), ("1", "2"), "100nF", 8000, 3000, 0)
    p7a = pin_points(u1a)["7"]
    p7b = pin_points(u1b)["7"]
    pc2 = pin_points(c1)["2"]
    out = tmp_path / "hidden.SchDoc"
    write(
        Drawing(
            (u1a, u1b, c1),
            (),
            (
                ("GND", p7a[0], p7a[1], 3),
                ("GND", p7b[0], p7b[1], 3),
                ("GND", pc2[0], pc2[1], 3),
            ),
            (),
            (),
            (),
        ),
        out,
    )
    view = read_sch([out])
    u1_7_pins = [p for p in view.pins if p.key == ("U1", "7")]
    assert len(u1_7_pins) == 2
    assert all(not p.hidden for p in u1_7_pins)
    gnd_grp = next(g for g in view.groups if ("U1", "7") in g)
    assert ("C1", "2") in gnd_grp
    assert view.names[gnd_grp] == "GND"


def test_chinese_comment(HL_SCH: Path, tmp_path: Path) -> None:
    syms = load_symbols([], [HL_SCH], tmp_path / "lib")
    c7 = Placed("C7", 1, _sym(syms, "Cap"), ("1", "2"), "破损", 2000, 3000, 0)
    out = tmp_path / "cn.SchDoc"
    write(Drawing((c7,), (), (), (), (), ()), out)
    view = read_sch([out])
    assert view.parts[0].comment == "破损"


def test_positions(HL_SCH: Path, tmp_path: Path) -> None:
    syms = load_symbols([], [HL_SCH], tmp_path / "lib")
    r1 = Placed("R1", 1, _sym(syms, "Res"), ("1", "2"), "10K", 2000, 3000, 0)
    out = tmp_path / "pos.SchDoc"
    write(Drawing((r1,), (), (), (), (), ()), out)
    view = read_sch([out])
    assert (view.parts[0].x, view.parts[0].y) == (200, 300)


def test_generic_box(tmp_path: Path) -> None:
    pads = tuple(str(i) for i in range(1, 9))
    u2 = Placed("U2", 1, None, pads, "UNKNOWN", 3000, 3000, 0)
    pts = pin_points(u2)
    assert len(pts) == 8
    assert len(set(pts.values())) == 8
    out = tmp_path / "box.SchDoc"
    write(Drawing((u2,), (), (), (), (), ()), out)
    view = read_sch([out])
    u2_pins = [p for p in view.pins if p.key[0] == "U2"]
    assert len(u2_pins) == 8
    assert len({(p.x, p.y) for p in u2_pins}) == 8
    svg = render_svg(out)
    assert "<svg" in svg


def test_unconnected_pin_stays_alone(HL_SCH: Path, tmp_path: Path) -> None:
    syms = load_symbols([], [HL_SCH], tmp_path / "lib")
    r1 = Placed("R1", 1, _sym(syms, "Res"), ("1", "2"), "10K", 2000, 3000, 0)
    p1 = pin_points(r1)["1"]
    out = tmp_path / "nc.SchDoc"
    write(Drawing((r1,), (), (), (), (p1,), ()), out)
    view = read_sch([out])
    assert frozenset({("R1", "1")}) in view.groups
    assert frozenset({("R1", "2")}) in view.groups


def test_generic_box_is_not_black(tmp_path: Path) -> None:
    box = Placed("U9", 1, None, ("1", "2", "3", "4"), "?", 2000, 3000, 0)
    out = tmp_path / "box.SchDoc"
    write(Drawing((box,), (), (), (), (), ()), out)
    assert 'fill="#000000" fill-opacity="1"' not in render_svg(out)
