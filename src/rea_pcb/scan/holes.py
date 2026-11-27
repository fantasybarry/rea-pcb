"""Classify every drilled hole as a via, a through-hole pad or a mounting hole.

Rules, per hole, looking at a ring just outside it on both sides:
- exposed metal at least THT_MIN_RING wide on a side -> through-hole pad;
- otherwise copper (masked, or a thin exposed via ring) on a side -> via;
- otherwise -> mounting hole (no copper; ignored).
A via whose copper reaches nothing on either side means the board has inner layers: stop.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry

from rea_pcb.model import BoardError
from rea_pcb.pcb_model import Side
from rea_pcb.scan.align import Aligned
from rea_pcb.scan.copper_img import CopperResult

logger = logging.getLogger(__name__)

# ponytail: tuned on synthetic scans; check on real ones (scan plan Task 11)
THT_MIN_RING = 12.0  # mils of exposed ring that make a through-hole pad
_RING = 6.0  # mils of ring inspected for copper
_SKIP = 2.5  # mils just outside the hole that copper_img leaves out (blurred hole edge)
_JOINED = 25.0  # copper reaching this far past the hole edge connects to something
_COVER = 0.5
_SIDES: tuple[Side, Side] = ("top", "bottom")


@dataclass(frozen=True)
class Hole:
    """One drilled hole in frame mils and what it is."""

    x: float
    y: float
    diameter: float
    kind: Literal["via", "pad", "mounting"]


def _ring(c: Point, inner: float, width: float) -> BaseGeometry:
    return c.buffer(inner + width).difference(c.buffer(inner))


def _covered(geom: BaseGeometry, ring: BaseGeometry) -> bool:
    return bool(geom.intersection(ring).area >= _COVER * ring.area)


def _joins(copper: BaseGeometry, c: Point, radius: float, ring: BaseGeometry) -> bool:
    pieces = copper.geoms if isinstance(copper, MultiPolygon) else [copper]
    touching = [p for p in pieces if isinstance(p, Polygon) and p.intersects(ring)]
    return any(p.hausdorff_distance(c) > radius + _JOINED for p in touching)


def find_holes(a: Aligned, cu: CopperResult) -> tuple[Hole, ...]:
    """Classify the backlit holes; raise BoardError when a via connects nothing."""
    holes: list[Hole] = []
    isolated: list[str] = []
    for x, y, d in a.holes:
        c = Point(x, y)
        r = d / 2 + _SKIP
        ring = _ring(c, r, _RING)
        wide = _ring(c, r, THT_MIN_RING - _SKIP)
        if any(_covered(cu.exposed[s], wide) for s in _SIDES):
            kind: Literal["via", "pad", "mounting"] = "pad"
        elif any(_covered(cu.copper[s], ring) for s in _SIDES):
            kind = "via"
            if not any(_joins(cu.copper[s], c, d / 2, ring) for s in _SIDES):
                isolated.append(f"({x:.0f}, {y:.0f})")
        else:
            kind = "mounting"
        holes.append(Hole(x, y, d, kind))
    if isolated:
        raise BoardError(
            "inner layers suspected: not supported "
            f"(via at {', '.join(isolated)} mils joins no copper on either side)"
        )
    logger.debug(
        "holes: %s", {k: sum(h.kind == k for h in holes) for k in ("via", "pad", "mounting")}
    )
    return tuple(holes)
