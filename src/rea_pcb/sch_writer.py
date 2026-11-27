"""Write Altium .SchDoc files and render SVG previews via altium-monkey."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from altium_monkey import (
    AltiumSchComponent,
    AltiumSchDesignator,
    AltiumSchDoc,
    AltiumSchParameter,
    AltiumSchPin,
    CoordPoint,
    PowerObjectStyle,
    Rotation90,
    TextJustification,
    TextOrientation,
    make_sch_junction,
    make_sch_net_label,
    make_sch_no_erc,
    make_sch_pin,
    make_sch_power_port,
    make_sch_rectangle,
    make_sch_wire,
)
from altium_monkey.altium_record_types import ColorValue, SchPointMils, SchRectMils

from rea_pcb.symbols import Symbol

logger = logging.getLogger(__name__)

_GENERIC_BOX_WIDTH = 600
_GENERIC_PIN_LENGTH = 200
_GENERIC_PIN_STEP = 100
_BODY_BORDER = ColorValue.from_hex("#800000")  # Altium's default symbol colours
_BODY_FILL = ColorValue.from_hex("#FFFFB0")
_GND_NAMES = frozenset({"GND", "AGND", "DGND", "PGND", "VSS", "GND_POWER", "GND_SIGNAL"})


@dataclass(frozen=True)
class Placed:
    """A single schematic symbol unit placed on a sheet (coordinates in mils)."""

    ref: str
    unit: int
    symbol: Symbol | None
    pads: tuple[str, ...]
    comment: str
    x: int
    y: int
    rotation: int


@dataclass(frozen=True)
class Drawing:
    """Complete schematic sheet drawing ready to serialize to .SchDoc."""

    parts: tuple[Placed, ...]
    wires: tuple[tuple[tuple[int, int], ...], ...]
    ports: tuple[tuple[str, int, int, int], ...]
    labels: tuple[tuple[str, int, int, int], ...]
    unconnected: tuple[tuple[int, int], ...]
    junctions: tuple[tuple[int, int], ...]


def _norm_orient(rotation: int) -> int:
    if rotation >= 4 or rotation <= -4:
        return (rotation // 90) % 4
    return rotation % 4


def _rotate_pt(dx: int, dy: int, orient: int) -> tuple[int, int]:
    if orient == 0:
        return (dx, dy)
    if orient == 1:
        return (-dy, dx)
    if orient == 2:
        return (-dx, -dy)
    return (dy, -dx)


def _generic_layout(
    pads: tuple[str, ...],
    rotation: int,
) -> tuple[dict[str, tuple[int, int]], tuple[int, int, int, int]]:
    n = len(pads)
    left_count = (n + 1) // 2
    right_count = n - left_count
    rows = max(left_count, right_count, 1)
    height = (rows + 1) * _GENERIC_PIN_STEP
    orient = _norm_orient(rotation)

    pts: dict[str, tuple[int, int]] = {}
    for i in range(left_count):
        ly = (rows - i) * _GENERIC_PIN_STEP
        pts[pads[i]] = _rotate_pt(-_GENERIC_PIN_LENGTH, ly, orient)
    for j in range(right_count):
        ly = (rows - j) * _GENERIC_PIN_STEP
        pts[pads[left_count + j]] = _rotate_pt(
            _GENERIC_BOX_WIDTH + _GENERIC_PIN_LENGTH, ly, orient
        )

    corners = [
        _rotate_pt(-_GENERIC_PIN_LENGTH, 0, orient),
        _rotate_pt(_GENERIC_BOX_WIDTH + _GENERIC_PIN_LENGTH, 0, orient),
        _rotate_pt(_GENERIC_BOX_WIDTH + _GENERIC_PIN_LENGTH, height, orient),
        _rotate_pt(-_GENERIC_PIN_LENGTH, height, orient),
    ]
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    return pts, (min(xs), min(ys), max(xs), max(ys))


@lru_cache(maxsize=256)
def _symbol_metrics(
    lib_path: str,
    symbol_name: str,
    unit: int,
    orient: int,
) -> tuple[dict[str, tuple[int, int]], tuple[int, int, int, int]]:
    doc = AltiumSchDoc(None)
    comp = doc.add_component_from_library(
        lib_path,
        symbol_name,
        "U1",
        0,
        0,
        orientation=orient,
        part_id=unit,
    )
    pins: dict[str, tuple[int, int]] = {}
    for child in comp.children:
        if isinstance(child, AltiumSchPin):
            owner_part = getattr(child, "owner_part_id", 0)
            if owner_part not in (0, -1, None, unit):
                continue
            desig = str(child.designator).strip()
            hx, hy = comp.get_pin_hotspot(desig)
            pins[desig] = (int(round(hx)), int(round(hy)))

    rect = comp.full_bounds_mils(include_pins=True, include_parameters=False, part_id=unit)
    if rect is not None:
        bbox = (
            int(round(rect.x1_mils)),
            int(round(rect.y1_mils)),
            int(round(rect.x2_mils)),
            int(round(rect.y2_mils)),
        )
    elif pins:
        xs = [pt[0] for pt in pins.values()]
        ys = [pt[1] for pt in pins.values()]
        bbox = (min(xs), min(ys), max(xs), max(ys))
    else:
        bbox = (-100, -100, 100, 100)
    return pins, bbox


def pin_points(p: Placed) -> Mapping[str, tuple[int, int]]:
    """Return electrical pin hotspots in mils for placed unit p."""
    if p.symbol is None:
        local_pts, _ = _generic_layout(p.pads, p.rotation)
    else:
        local_pts, _ = _symbol_metrics(
            str(p.symbol.library), p.symbol.name, p.unit, _norm_orient(p.rotation)
        )
    return {desig: (p.x + dx, p.y + dy) for desig, (dx, dy) in local_pts.items()}


def bounds(p: Placed) -> tuple[int, int, int, int]:
    """Return (min_x, min_y, max_x, max_y) in mils covering body and pins."""
    if p.symbol is None:
        _, (x1, y1, x2, y2) = _generic_layout(p.pads, p.rotation)
    else:
        _, (x1, y1, x2, y2) = _symbol_metrics(
            str(p.symbol.library), p.symbol.name, p.unit, _norm_orient(p.rotation)
        )
    return (p.x + x1, p.y + y1, p.x + x2, p.y + y2)


def _configure_a3_sheet(doc: AltiumSchDoc) -> None:
    header = doc.objects[0]
    header.sheet_style = 1  # A3
    header.use_custom_sheet = False
    header.custom_x = 1500
    header.custom_y = 950
    header.workspace_orientation = 0


def _place_generic_box(doc: AltiumSchDoc, p: Placed) -> AltiumSchComponent:
    n = len(p.pads)
    left_count = (n + 1) // 2
    right_count = n - left_count
    rows = max(left_count, right_count, 1)
    height = (rows + 1) * _GENERIC_PIN_STEP
    orient = _norm_orient(p.rotation)

    comp = doc.add_component(
        lib_reference=f"BOX_{p.ref}",
        designator=p.ref,
        x=p.x,
        y=p.y,
        library_path="*",
        part_id=1,
        part_count=2,
    )
    comp.set_part_count(2)
    comp.library_path = "*"

    c1 = _rotate_pt(0, 0, orient)
    c2 = _rotate_pt(_GENERIC_BOX_WIDTH, height, orient)
    rect = make_sch_rectangle(
        bounds_mils=SchRectMils(
            p.x + min(c1[0], c2[0]),
            p.y + min(c1[1], c2[1]),
            p.x + max(c1[0], c2[0]),
            p.y + max(c1[1], c2[1]),
        ),
        color=_BODY_BORDER,  # without colours Altium reads the box as solid black
        fill_color=_BODY_FILL,
    )
    doc.add_object(rect, owner=comp)

    left_rot = Rotation90((2 + orient) % 4)
    right_rot = Rotation90(orient % 4)

    for i in range(left_count):
        ly = (rows - i) * _GENERIC_PIN_STEP
        rx, ry = _rotate_pt(0, ly, orient)
        pad_num = p.pads[i]
        pin = make_sch_pin(
            designator=pad_num,
            name=pad_num,
            location_mils=SchPointMils(p.x + rx, p.y + ry),
            orientation=left_rot,
            length_mils=float(_GENERIC_PIN_LENGTH),
            owner_part_id=1,
        )
        doc.add_object(pin, owner=comp)

    for j in range(right_count):
        ly = (rows - j) * _GENERIC_PIN_STEP
        rx, ry = _rotate_pt(_GENERIC_BOX_WIDTH, ly, orient)
        pad_num = p.pads[left_count + j]
        pin = make_sch_pin(
            designator=pad_num,
            name=pad_num,
            location_mils=SchPointMils(p.x + rx, p.y + ry),
            orientation=right_rot,
            length_mils=float(_GENERIC_PIN_LENGTH),
            owner_part_id=1,
        )
        doc.add_object(pin, owner=comp)

    return comp


def text_placement(p: Placed) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return ((desig_x, desig_y), (comment_x, comment_y)) in mils avoiding pin edges."""
    bx1, by1, bx2, by2 = bounds(p)
    pts = pin_points(p)
    has_top = any(py >= by2 - 10 for _, py in pts.values())
    has_bottom = any(py <= by1 + 10 for _, py in pts.values())
    has_left = any(px <= bx1 + 10 for px, _ in pts.values())
    has_right = any(px >= bx2 - 10 for px, _ in pts.values())

    if (has_top or has_bottom) and not has_left and not has_right:
        mid_y = (by1 + by2) // 2
        return ((bx2 + 60, mid_y + 20), (bx2 + 60, mid_y - 110))
    if not has_top:
        return ((bx1, by2 + 220), (bx1, by2 + 90))
    return ((bx1, by2 + 480), (bx1, by2 + 340))


def _position_texts(comp: AltiumSchComponent, p: Placed) -> None:
    (desig_x, desig_y), (comment_x, comment_y) = text_placement(p)

    for child in comp.children:
        if isinstance(child, AltiumSchDesignator):
            child.location = CoordPoint.from_mils(desig_x, desig_y)

    param = comp.set_comment(
        p.comment, x=comment_x - p.x, y=comment_y - p.y, visible=bool(p.comment)
    )
    if isinstance(param, AltiumSchParameter):
        param.location = CoordPoint.from_mils(comment_x, comment_y)


def _power_style(name: str) -> PowerObjectStyle:
    upper = name.strip().upper()
    if upper in _GND_NAMES or upper.startswith("GND") or upper.endswith("GND"):
        return PowerObjectStyle.GND_POWER
    return PowerObjectStyle.BAR


def write(d: Drawing, path: Path) -> None:
    """Serialize Drawing to an Altium .SchDoc file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = AltiumSchDoc(None)
    _configure_a3_sheet(doc)

    for p in d.parts:
        if p.symbol is None:
            comp = _place_generic_box(doc, p)
        else:
            comp = doc.add_component_from_library(
                str(p.symbol.library),
                p.symbol.name,
                p.ref,
                p.x,
                p.y,
                orientation=_norm_orient(p.rotation),
                part_id=p.unit,
            )
            comp.set_part_count(p.symbol.units + 1)
            comp.library_path = "*"
            for child in comp.children:
                if isinstance(child, AltiumSchPin):
                    child.is_hidden = False
        _position_texts(comp, p)

    for wire_pts in d.wires:
        if len(wire_pts) < 2:
            continue
        wire = make_sch_wire(points_mils=[SchPointMils(x, y) for x, y in wire_pts])
        doc.add_object(wire)

    for text, x, y, rot in d.ports:
        port = make_sch_power_port(
            location_mils=SchPointMils(x, y),
            text=text,
            style=_power_style(text),
            orientation=TextOrientation(_norm_orient(rot)),
            show_net_name=True,
        )
        doc.add_object(port)

    for text, x, y, rot in d.labels:
        if rot == 2:
            lbl_ori, lbl_just = TextOrientation.DEGREES_0, TextJustification.BOTTOM_RIGHT
        elif rot == 4:
            lbl_ori, lbl_just = TextOrientation.DEGREES_0, TextJustification.TOP_LEFT
        elif rot == 6:
            lbl_ori, lbl_just = TextOrientation.DEGREES_0, TextJustification.TOP_RIGHT
        else:
            lbl_ori, lbl_just = TextOrientation(_norm_orient(rot)), TextJustification.BOTTOM_LEFT
        label = make_sch_net_label(
            location_mils=SchPointMils(x, y),
            text=text,
            orientation=lbl_ori,
            justification=lbl_just,
        )
        doc.add_object(label)

    for x, y in d.unconnected:
        no_erc = make_sch_no_erc(location_mils=SchPointMils(x, y))
        doc.add_object(no_erc)

    for x, y in d.junctions:
        junc = make_sch_junction(location_mils=SchPointMils(x, y))
        doc.add_object(junc)

    doc.save(str(path))
    logger.debug("Wrote SchDoc %s (%d placed units, %d wires)", path, len(d.parts), len(d.wires))


def render_svg(path: Path) -> str:
    """Render a saved .SchDoc file to an SVG string."""
    doc = AltiumSchDoc(str(path))
    return str(doc.to_svg(include_border=True))
