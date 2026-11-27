"""Schematic-grade board model: read from a .PcbDoc, write to a .PcbDoc, or hand to the v1 step."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from altium_monkey import AltiumPcbDoc, PadShape
from shapely import union_all
from shapely.affinity import rotate
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Point, Polygon, box
from shapely.geometry.base import BaseGeometry

from rea_pcb.board import (
    _RAW_TO_MIL,
    COPPER_LAYERS,
    MULTILAYER,
    _arc_shape,
    _check_not_plane,
    _extract_parts,
    _fill_shape,
    _is_copper_region,
    _region_shape,
    _track_shape,
)
from rea_pcb.model import Board, BoardError, Copper, PadKey, Part

logger = logging.getLogger(__name__)

Side = Literal["top", "bottom"]
_SIDE_LAYER: dict[Side, int] = {"top": 1, "bottom": 32}
_LAYER_SIDE: dict[int, Side] = {1: "top", 32: "bottom"}
_TWO_LAYERS = frozenset(_LAYER_SIDE)


@dataclass(frozen=True)
class PadGeom:
    """One physical pad in mils. side None means through-hole (both sides)."""

    number: str
    x: float
    y: float
    w: float
    h: float
    rotation: float
    round: bool
    side: Side | None
    hole: float


@dataclass(frozen=True)
class PartGeom:
    """A component with its pads, in mils."""

    ref: str
    comment: str
    footprint: str
    side: Side
    x: float
    y: float
    rotation: float
    pads: tuple[PadGeom, ...]


@dataclass(frozen=True)
class ViaGeom:
    """A plated hole joining top and bottom copper, in mils."""

    x: float
    y: float
    diameter: float
    hole: float


@dataclass(frozen=True)
class PcbModel:
    """Everything the schematic step needs from a board: outline, parts, copper, vias."""

    name: str
    outline: Polygon
    parts: tuple[PartGeom, ...]
    copper: Mapping[Side, BaseGeometry]
    vias: tuple[ViaGeom, ...]


def pad_polygon(p: PadGeom) -> BaseGeometry:
    """Return the pad's copper outline (round pads with w != h are stadiums)."""
    if p.round and math.isclose(p.w, p.h, rel_tol=1e-4):
        geom: BaseGeometry = Point(p.x, p.y).buffer(p.w / 2)
    elif p.round:
        d, r = abs(p.w - p.h) / 2, min(p.w, p.h) / 2
        ends = [(p.x - d, p.y), (p.x + d, p.y)] if p.w > p.h else [(p.x, p.y - d), (p.x, p.y + d)]
        geom = LineString(ends).buffer(r)
    else:
        geom = box(p.x - p.w / 2, p.y - p.h / 2, p.x + p.w / 2, p.y + p.h / 2)
    return rotate(geom, p.rotation, origin=(p.x, p.y)) if p.rotation % 360 else geom


def _pad_geom(pad: Any) -> PadGeom:
    through = pad.layer == MULTILAYER or (pad.hole_size or 0) > 0
    side: Side | None = None if through else _LAYER_SIDE.get(pad.layer)
    if side == "bottom" and pad.bot_width > 0 and pad.bot_height > 0:
        w, h, shape = pad.bot_width, pad.bot_height, pad.bot_shape
    else:
        w, h = pad.top_width or pad.width, pad.top_height or pad.height
        shape = pad.top_shape or pad.shape
    return PadGeom(
        number=str(pad.designator),
        x=pad.x * _RAW_TO_MIL,
        y=pad.y * _RAW_TO_MIL,
        w=max(w * _RAW_TO_MIL, 0.1),
        h=max(h * _RAW_TO_MIL, 0.1),
        rotation=float(pad.rotation or 0.0),
        round=shape == int(PadShape.CIRCLE),
        side=side,
        hole=(pad.hole_size or 0) * _RAW_TO_MIL,
    )


def _layer_side(layer: int) -> Side | None:
    """Map a copper layer to a side; refuse inner layers, ignore non-copper layers."""
    _check_not_plane(layer)
    if layer in COPPER_LAYERS and layer not in _TWO_LAYERS:
        raise BoardError("only 1-2 layer boards are supported (copper found on an inner layer)")
    return _LAYER_SIDE.get(layer)


def _side_shapes(doc: AltiumPcbDoc) -> Iterator[tuple[Side, BaseGeometry]]:
    for track in doc.tracks:
        side = _layer_side(track.layer)
        if side and not (track.is_keepout or track.is_polygon_outline):
            yield side, _track_shape(track)
    for arc in doc.arcs:
        side = _layer_side(arc.layer)
        if side and not (arc.is_keepout or arc.is_polygon_outline):
            yield side, _arc_shape(arc)
    for fill in doc.fills:
        side = _layer_side(fill.layer)
        if side and not (fill.is_keepout or fill.is_polygon_outline):
            yield side, _fill_shape(fill)
    for region in (*doc.regions, *doc.shapebased_regions):
        side = _layer_side(region.layer) if _is_copper_region(region) else None
        shape = _region_shape(region) if side else None
        if side and shape is not None:
            yield side, shape


def model_from_pcbdoc(path: Path) -> PcbModel:
    """Read a 1-2 layer .PcbDoc into a PcbModel (free pads become copper or vias)."""
    path = Path(path)
    try:
        doc = AltiumPcbDoc.from_file(str(path))
    except Exception as exc:
        raise BoardError(f"{path}: not an Altium PCB ({exc})") from exc

    parts = _extract_parts(doc)
    pads_by_comp: dict[int, list[PadGeom]] = {i: [] for i in range(len(parts))}
    shapes: dict[Side, list[BaseGeometry]] = {"top": [], "bottom": []}
    vias: list[ViaGeom] = []
    for pad in doc.pads:
        if pad.is_keepout:
            continue
        geom = _pad_geom(pad)
        idx = pad.component_index
        if idx is not None and 0 <= idx < len(parts):
            pads_by_comp[idx].append(geom)
        elif geom.side is None:
            vias.append(ViaGeom(geom.x, geom.y, max(geom.w, geom.h), geom.hole))
        else:
            shapes[geom.side].append(pad_polygon(geom))

    for side, shape in _side_shapes(doc):
        shapes[side].append(shape)
    for via in doc.vias:
        if not via.is_keepout:
            vias.append(
                ViaGeom(
                    via.x * _RAW_TO_MIL,
                    via.y * _RAW_TO_MIL,
                    via.diameter * _RAW_TO_MIL,
                    via.hole_size * _RAW_TO_MIL,
                )
            )

    part_geoms = tuple(
        PartGeom(
            ref=p.ref,
            comment=p.comment,
            footprint=p.footprint,
            side="bottom" if str(comp.layer).upper() == "BOTTOM" else "top",
            x=p.x,
            y=p.y,
            rotation=float(comp.get_rotation_degrees()),
            pads=tuple(pads_by_comp[i]),
        )
        for i, (p, comp) in enumerate(zip(parts, doc.components, strict=True))
    )
    points = list(doc.board.outline.points_mils)
    copper: dict[Side, BaseGeometry] = {side: union_all(g) for side, g in shapes.items()}
    if len(points) >= 3:
        outline = Polygon(points)
    else:  # no outline drawn: the copper's bounding box
        everything = [*copper.values(), *(pad_polygon(p) for q in part_geoms for p in q.pads)]
        outline = box(*union_all(everything).bounds)
    logger.debug("Model %s: %d parts, %d vias", path.stem, len(part_geoms), len(vias))
    return PcbModel(path.stem, outline, part_geoms, copper, tuple(vias))


def _polygons(geom: BaseGeometry) -> Iterator[Polygon]:
    if isinstance(geom, Polygon):
        yield geom
    elif isinstance(geom, MultiPolygon):
        yield from geom.geoms
    elif isinstance(geom, GeometryCollection):
        for g in geom.geoms:
            yield from _polygons(g)


def write_pcb(model: PcbModel, path: Path) -> None:
    """Write a .PcbDoc: outline, components, pads, copper regions and vias. No nets."""
    doc = AltiumPcbDoc()
    doc.set_outline_vertices_mils(list(model.outline.exterior.coords)[:-1])
    for part in model.parts:
        doc.add_component(
            designator=part.ref,
            footprint=part.footprint,
            position_mils=(part.x, part.y),
            layer=part.side.upper(),
            rotation_degrees=part.rotation,
        )
        idx = len(doc.components) - 1
        for p in part.pads:
            pad = doc.add_pad(
                designator=p.number,
                position_mils=(p.x, p.y),
                width_mils=p.w,
                height_mils=p.h,
                layer=p.side.upper() if p.side else "MULTI_LAYER",
                shape=PadShape.CIRCLE if p.round else PadShape.RECTANGLE,
                rotation_degrees=p.rotation,
                hole_size_mils=p.hole,
                plated=True if p.hole > 0 else None,
            )
            pad.component_index = idx
        if part.comment:
            text = doc.add_text(
                text=part.comment,
                position_mils=(part.x, part.y),
                height_mils=40,
                layer=f"{part.side.upper()}_OVERLAY",
                is_comment=True,
            )
            text.component_index = idx
    for side, geom in model.copper.items():
        for poly in _polygons(geom):
            doc.add_region(
                outline_points_mils=list(poly.exterior.coords)[:-1],
                layer=side.upper(),
                hole_points_mils=[list(r.coords)[:-1] for r in poly.interiors] or None,
            )
    for v in model.vias:
        doc.add_via(position_mils=(v.x, v.y), diameter_mils=v.diameter, hole_size_mils=v.hole)
    doc.save(Path(path))
    logger.debug("Wrote %s: %d parts, %d vias", path, len(model.parts), len(model.vias))


def board_from_model(m: PcbModel) -> Board:
    """Return the v1 Board for a model, so find_groups runs without writing a file."""
    parts: list[Part] = []
    copper: list[Copper] = []
    for part in m.parts:
        numbers = tuple(dict.fromkeys(p.number for p in part.pads))
        parts.append(Part(part.ref, part.comment, part.footprint, numbers, None, part.x, part.y))
        for p in part.pads:
            layers = COPPER_LAYERS if p.side is None else frozenset({_SIDE_LAYER[p.side]})
            key: PadKey = (part.ref, p.number)
            copper.append(Copper(pad_polygon(p), layers, key, None))
    for side, geom in m.copper.items():
        layer = frozenset({_SIDE_LAYER[side]})
        copper.extend(Copper(poly, layer, None, None) for poly in _polygons(geom))
    for v in m.vias:
        copper.append(Copper(Point(v.x, v.y).buffer(v.diameter / 2), COPPER_LAYERS, None, None))
    return Board(m.name, tuple(parts), tuple(copper))
