"""Read Altium .PcbDoc files into normalized Board models."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from altium_monkey import AltiumPcbDoc, PadShape, PcbRegionKind
from shapely.affinity import rotate
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry

from rea_pcb.model import Board, BoardError, Copper, PadKey, Part

logger = logging.getLogger(__name__)

_RAW_TO_MIL = 1.0 / 10000.0
COPPER_LAYERS: frozenset[int] = frozenset(range(1, 33))
PLANE_LAYERS: frozenset[int] = frozenset(range(39, 55))
MULTILAYER = 74
_ARC_SEGMENTS_PER_CIRCLE = 64


def check_unique(parts: Sequence[Part]) -> None:
    """Raise BoardError if two parts share a designator."""
    seen: set[str] = set()
    for p in parts:
        if p.ref in seen:
            raise BoardError(f"Duplicate component designator: {p.ref}")
        seen.add(p.ref)


def _check_not_plane(layer: int) -> None:
    if layer in PLANE_LAYERS:
        raise BoardError("internal planes are not supported")


def _net_name(nets: Sequence[str], net_index: int | None) -> str | None:
    if net_index is None or net_index < 0 or net_index >= len(nets):
        return None
    name = nets[net_index].strip()
    return name or None


def _sample_arc_points(
    cx: float,
    cy: float,
    radius: float,
    start_deg: float,
    end_deg: float,
) -> list[tuple[float, float]]:
    sweep = (end_deg - start_deg) % 360.0
    if math.isclose(sweep, 0.0, abs_tol=1e-6) and not math.isclose(
        start_deg, end_deg, abs_tol=1e-6
    ):
        sweep = 360.0
    steps = max(4, int(math.ceil(abs(sweep) / 360.0 * _ARC_SEGMENTS_PER_CIRCLE)))
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        ang = math.radians(start_deg + sweep * (i / steps))
        pts.append((cx + radius * math.cos(ang), cy + radius * math.sin(ang)))
    return pts


def _track_shape(track: Any) -> BaseGeometry:
    x1 = track.start_x * _RAW_TO_MIL
    y1 = track.start_y * _RAW_TO_MIL
    x2 = track.end_x * _RAW_TO_MIL
    y2 = track.end_y * _RAW_TO_MIL
    radius = max(track.width * _RAW_TO_MIL * 0.5, 0.05)
    if math.isclose(x1, x2, abs_tol=1e-6) and math.isclose(y1, y2, abs_tol=1e-6):
        return Point(x1, y1).buffer(radius)
    return LineString([(x1, y1), (x2, y2)]).buffer(radius, cap_style="round")


def _arc_shape(arc: Any) -> BaseGeometry:
    cx = arc.center_x * _RAW_TO_MIL
    cy = arc.center_y * _RAW_TO_MIL
    r = max(arc.radius * _RAW_TO_MIL, 0.0)
    half_w = max(arc.width * _RAW_TO_MIL * 0.5, 0.05)
    if r <= 1e-6:
        return Point(cx, cy).buffer(half_w)
    pts = _sample_arc_points(cx, cy, r, float(arc.start_angle), float(arc.end_angle))
    return LineString(pts).buffer(half_w, cap_style="round")


def _pad_shape(pad: Any) -> BaseGeometry:
    cx = pad.x * _RAW_TO_MIL
    cy = pad.y * _RAW_TO_MIL
    if pad.layer == 32 and pad.bot_width > 0 and pad.bot_height > 0:
        w = pad.bot_width * _RAW_TO_MIL
        h = pad.bot_height * _RAW_TO_MIL
        shape_code = pad.bot_shape
    else:
        w = (pad.top_width or pad.width) * _RAW_TO_MIL
        h = (pad.top_height or pad.height) * _RAW_TO_MIL
        shape_code = pad.top_shape or pad.shape

    w = max(w, 0.1)
    h = max(h, 0.1)
    geom: BaseGeometry
    if shape_code == int(PadShape.CIRCLE):
        if math.isclose(w, h, rel_tol=1e-4, abs_tol=1e-4):
            geom = Point(cx, cy).buffer(w * 0.5)
        elif w > h:
            d = (w - h) * 0.5
            geom = LineString([(cx - d, cy), (cx + d, cy)]).buffer(h * 0.5, cap_style="round")
        else:
            d = (h - w) * 0.5
            geom = LineString([(cx, cy - d), (cx, cy + d)]).buffer(w * 0.5, cap_style="round")
    elif shape_code == int(PadShape.OCTAGONAL):
        hw, hh = w * 0.5, h * 0.5
        cut = min(hw, hh) * 0.41421356
        geom = Polygon(
            [
                (cx - hw + cut, cy - hh),
                (cx + hw - cut, cy - hh),
                (cx + hw, cy - hh + cut),
                (cx + hw, cy + hh - cut),
                (cx + hw - cut, cy + hh),
                (cx - hw + cut, cy + hh),
                (cx - hw, cy + hh - cut),
                (cx - hw, cy - hh + cut),
            ]
        )
    else:
        geom = box(cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5)

    rot = float(getattr(pad, "rotation", 0.0) or 0.0)
    if not math.isclose(rot % 360.0, 0.0, abs_tol=1e-4):
        geom = rotate(geom, rot, origin=(cx, cy))
    return geom


def _fill_shape(fill: Any) -> BaseGeometry:
    x1 = fill.pos1_x * _RAW_TO_MIL
    y1 = fill.pos1_y * _RAW_TO_MIL
    x2 = fill.pos2_x * _RAW_TO_MIL
    y2 = fill.pos2_y * _RAW_TO_MIL
    geom: BaseGeometry = box(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
    rot = float(getattr(fill, "rotation", 0.0) or 0.0)
    if not math.isclose(rot % 360.0, 0.0, abs_tol=1e-4):
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        geom = rotate(geom, rot, origin=(cx, cy))
    return geom


def _vertices_to_ring(vertices: Sequence[Any]) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for v in vertices:
        if hasattr(v, "x_mils"):
            x, y = float(v.x_mils), float(v.y_mils)
        else:
            x, y = float(v.x) * _RAW_TO_MIL, float(v.y) * _RAW_TO_MIL

        if getattr(v, "is_round", False) and getattr(v, "radius", 0) > 0:
            cx = float(v.center_x) * _RAW_TO_MIL
            cy = float(v.center_y) * _RAW_TO_MIL
            r = float(v.radius) * _RAW_TO_MIL
            arc_pts = _sample_arc_points(cx, cy, r, float(v.start_angle), float(v.end_angle))
            pts.extend(arc_pts)
        else:
            pts.append((x, y))
    return pts


def _region_shape(region: Any) -> BaseGeometry | None:
    ext = _vertices_to_ring(region.outline_vertices)
    if len(ext) < 3:
        return None
    holes: list[list[tuple[float, float]]] = []
    for hole_verts in getattr(region, "hole_vertices", ()):
        ring = _vertices_to_ring(hole_verts)
        if len(ring) >= 3:
            holes.append(ring)
    poly: BaseGeometry = Polygon(ext, holes)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty:
        return None
    return poly


def _via_layers(via: Any) -> frozenset[int]:
    _check_not_plane(via.layer)
    start = int(getattr(via, "layer_start", 0) or 0)
    end = int(getattr(via, "layer_end", 0) or 0)
    if start and end:
        _check_not_plane(start)
        _check_not_plane(end)
        lo, hi = min(start, end), max(start, end)
        return frozenset(layer for layer in range(lo, hi + 1) if layer in COPPER_LAYERS)
    if via.layer == MULTILAYER:
        return COPPER_LAYERS
    if via.layer in COPPER_LAYERS:
        return frozenset({via.layer})
    return frozenset()


def _pad_layers(pad: Any) -> frozenset[int]:
    _check_not_plane(pad.layer)
    if pad.layer == MULTILAYER or getattr(pad, "hole_size", 0) > 0:
        return COPPER_LAYERS
    if pad.layer in COPPER_LAYERS:
        return frozenset({pad.layer})
    return frozenset()


def _is_copper_region(region: Any) -> bool:
    if getattr(region, "is_keepout", False):
        return False
    if getattr(region, "is_board_cutout", False):
        return False
    if getattr(region, "is_polygon_outline", False):
        return False
    kind = getattr(region, "region_kind", PcbRegionKind.COPPER)
    return bool(kind == PcbRegionKind.COPPER)


def _extract_parts(doc: AltiumPcbDoc) -> tuple[Part, ...]:
    comments: dict[int, str] = {}
    for text in doc.texts:
        idx = text.component_index
        if idx is not None and text.is_comment:
            comments[idx] = (text.text_content or "").strip()

    pads_by_comp: dict[int, list[str]] = {i: [] for i in range(len(doc.components))}
    for pad in doc.pads:
        idx = pad.component_index
        if idx is not None and 0 <= idx < len(doc.components):
            pads_by_comp[idx].append(str(pad.designator))

    parts: list[Part] = []
    for idx, comp in enumerate(doc.components):
        x_mils, y_mils = doc.get_component_origin_mils(idx, origin_relative=False)
        src_sym = (comp.source_lib_reference or "").strip() or None
        parts.append(
            Part(
                ref=comp.designator.strip(),
                comment=comments.get(idx, ""),
                footprint=(comp.footprint or "").strip(),
                pads=tuple(dict.fromkeys(pads_by_comp[idx])),
                source_symbol=src_sym,
                x=float(x_mils),
                y=float(y_mils),
            )
        )
    check_unique(parts)
    return tuple(parts)


def _extract_copper(doc: AltiumPcbDoc, parts: Sequence[Part]) -> tuple[Copper, ...]:
    nets = [n.name for n in doc.nets]
    items: list[Copper] = []

    for track in doc.tracks:
        if track.is_keepout or track.is_polygon_outline:
            continue
        _check_not_plane(track.layer)
        if track.layer not in COPPER_LAYERS:
            continue
        items.append(
            Copper(
                shape=_track_shape(track),
                layers=frozenset({track.layer}),
                pad=None,
                net=_net_name(nets, track.net_index),
            )
        )

    for arc in doc.arcs:
        if arc.is_keepout or arc.is_polygon_outline:
            continue
        _check_not_plane(arc.layer)
        if arc.layer not in COPPER_LAYERS:
            continue
        items.append(
            Copper(
                shape=_arc_shape(arc),
                layers=frozenset({arc.layer}),
                pad=None,
                net=_net_name(nets, arc.net_index),
            )
        )

    for via in doc.vias:
        if via.is_keepout:
            continue
        layers = _via_layers(via)
        if not layers:
            continue
        radius = max(via.diameter * _RAW_TO_MIL * 0.5, 0.5)
        items.append(
            Copper(
                shape=Point(via.x * _RAW_TO_MIL, via.y * _RAW_TO_MIL).buffer(radius),
                layers=layers,
                pad=None,
                net=_net_name(nets, via.net_index),
            )
        )

    for pad in doc.pads:
        if pad.is_keepout:
            continue
        layers = _pad_layers(pad)
        if not layers:
            continue
        pad_key: PadKey | None = None
        idx = pad.component_index
        if idx is not None and 0 <= idx < len(parts):
            pad_key = (parts[idx].ref, str(pad.designator))
        items.append(
            Copper(
                shape=_pad_shape(pad),
                layers=layers,
                pad=pad_key,
                net=_net_name(nets, pad.net_index),
            )
        )

    for fill in doc.fills:
        if fill.is_keepout or fill.is_polygon_outline:
            continue
        _check_not_plane(fill.layer)
        if fill.layer not in COPPER_LAYERS:
            continue
        items.append(
            Copper(
                shape=_fill_shape(fill),
                layers=frozenset({fill.layer}),
                pad=None,
                net=_net_name(nets, fill.net_index),
            )
        )

    for region in (*doc.regions, *doc.shapebased_regions):
        if not _is_copper_region(region):
            continue
        _check_not_plane(region.layer)
        if region.layer not in COPPER_LAYERS:
            continue
        geom = _region_shape(region)
        if geom is None:
            continue
        items.append(
            Copper(
                shape=geom,
                layers=frozenset({region.layer}),
                pad=None,
                net=_net_name(nets, region.net_index),
            )
        )

    return tuple(items)


def read_board(path: Path) -> Board:
    """Read an Altium .PcbDoc file (read-only) into a normalized Board."""
    path = Path(path)
    if not path.is_file():
        raise BoardError(f"{path}: file not found")
    try:
        doc = AltiumPcbDoc.from_file(str(path))
    except Exception as exc:
        raise BoardError(f"{path}: not an Altium PCB ({exc})") from exc

    parts = _extract_parts(doc)
    copper = _extract_copper(doc, parts)
    logger.debug(
        "Read board %s: %d parts, %d copper primitives", path.stem, len(parts), len(copper)
    )
    return Board(name=path.stem, parts=parts, copper=copper)
