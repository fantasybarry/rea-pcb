"""Parts from the scans: bodies, the pads under them, package, pin 1 and pad numbers.

Bodies are where the populated scan differs from the bare one. Pads are the exposed-metal blobs
(through-hole pads merged across both sides). A dumbbell-shaped blob is split back into pads and
the metal between them is kept as a bridge, for a probe task: solder left after desoldering.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from shapely import union_all
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry

from rea_pcb.pcb_model import Side
from rea_pcb.scan.align import Aligned, geom_to_mask, mask_to_geom, px_to_frame
from rea_pcb.scan.copper_img import CopperResult
from rea_pcb.scan.holes import Hole
from rea_pcb.scan.packages import Footprint, PadBlob, classify, match_footprints, number_pads

logger = logging.getLogger(__name__)

# ponytail: tuned on synthetic scans; retune on real ones (scan plan Task 11)
_SHRINK = 2.2  # mils copper_img grew exposed pads by (blurred rim)
_BODY_DIFF = 25.0  # populated vs bare colour distance (Lab) that marks a body
_MIN_BODY = 150.0  # square mils
_REACH = 40.0  # pads this close to a body belong to it
_SOLIDITY = 0.85  # less than this, a blob may be pads joined by solder
_ROUND_FILL = 0.88  # a pad filling less of its rectangle than this is round (circle: 0.785)
_NEIGHBOURS = 60.0  # mils: pads farther apart than this are not checked for solder between
_BAND_DIFF = 80.0  # a stripe this much brighter or darker than the body is a band
_SIDES: tuple[Side, Side] = ("top", "bottom")


Bridge = tuple[int, int, BaseGeometry, Side]  # pad index, pad index, metal between, its side


Loose = tuple[str, BaseGeometry]  # ("body", no pads under it) or ("pads", no body over them)


@dataclass(frozen=True)
class FoundPart:
    """One part found in the scans; numbers None means pin 1 could not be placed."""

    body: Polygon
    side: Side
    pads: tuple[PadBlob, ...]
    package: str
    footprint: str
    numbers: tuple[str, ...] | None
    pin1_seen: bool
    bridges: tuple[Bridge, ...]


@dataclass
class _Pad:
    blob: PadBlob
    poly: Polygon


def _pieces(geom: BaseGeometry, min_area: float = 0.0) -> list[Polygon]:
    if isinstance(geom, Polygon):
        return [geom] if not geom.is_empty and geom.area > min_area else []
    if isinstance(geom, MultiPolygon | GeometryCollection):
        return [p for g in geom.geoms for p in _pieces(g, min_area)]
    return []


def _blob(poly: Polygon, side: Side | None) -> PadBlob:
    rect = poly.minimum_rotated_rectangle
    xs, ys = rect.exterior.coords.xy
    e1 = (xs[1] - xs[0], ys[1] - ys[0])
    e2 = (xs[2] - xs[1], ys[2] - ys[1])
    a1 = math.degrees(math.atan2(e1[1], e1[0]))
    a = (a1 + 45) % 90 - 45  # the edge direction closest to the x axis
    w, h = (math.hypot(*e1), math.hypot(*e2))
    if abs(((a1 - a) % 180) - 90) < 1:  # e1 is the vertical-ish edge
        w, h = h, w
    c = poly.centroid
    filled = Polygon(poly.exterior)  # a through-hole ring counts with its hole
    if filled.area < _ROUND_FILL * rect.area:  # a circle fills pi/4 of its square
        return PadBlob(c.x, c.y, w, h, 0.0, side, round=True)
    return PadBlob(c.x, c.y, w, h, a, side)


def _split(poly: Polygon) -> tuple[list[Polygon], list[Polygon]]:
    """A blob -> (pads, bridges). Compact blobs are one pad."""
    poly = Polygon(poly.exterior)  # a through-hole ring is one compact pad, not a dumbbell
    if poly.area / poly.convex_hull.area >= _SOLIDITY:
        return [poly], []
    for r in (3.0, 5.0, 8.0, 12.0):
        pads = _pieces(poly.buffer(-r).buffer(r), 20.0)
        if len(pads) >= 2:
            return pads, _pieces(poly.difference(union_all(pads).buffer(1.0)), 5.0)
    return [poly], []


def _neck(blob: BaseGeometry, a: Polygon, b: Polygon) -> BaseGeometry | None:
    """The blob's metal in a thin strip across the gap halfway between two pads; None if none.

    The strip runs perpendicular to the line joining the pads and is longer than any pad, so
    removing it cuts every path through the gap: a thinner cut leaves a rim that keeps the short.
    """
    if a.distance(b) > _NEIGHBOURS:  # far apart: not checked for solder between
        return None
    ca, cb = a.centroid, b.centroid
    dx, dy = cb.x - ca.x, cb.y - ca.y
    length = math.hypot(dx, dy)
    if length == 0:
        return None
    mid = Point((ca.x + cb.x) / 2, (ca.y + cb.y) / 2)
    reach = max(a.length, b.length)  # longer than either pad is wide
    across = LineString(
        [
            (mid.x - dy / length * reach, mid.y + dx / length * reach),
            (mid.x + dy / length * reach, mid.y - dx / length * reach),
        ]
    )
    strip = across.buffer(1.5, cap_style="flat")
    if strip.intersects(a) or strip.intersects(b):
        return None  # the gap is too narrow to tell solder from the pads
    neck = blob.intersection(strip)
    return neck if neck.area > 2 else None


def _pads(cu: CopperResult, holes: Sequence[Hole]) -> tuple[list[_Pad], list[Bridge]]:
    pads: list[_Pad] = []
    bridges: list[Bridge] = []
    for side in _SIDES:
        for blob in _pieces(cu.exposed[side]):
            for piece in _pieces(blob.buffer(-_SHRINK), 4.0):
                found, _ = _split(piece)
                start = len(pads)
                pads.extend(_Pad(_blob(p, side), p) for p in found)
                if len(found) < 2:
                    continue
                for i in range(start, len(pads)):
                    for j in range(i + 1, len(pads)):
                        neck = _neck(blob, pads[i].poly, pads[j].poly)
                        if neck is not None:
                            bridges.append((i, j, neck, side))
    pads, bridges = _split_by_holes(pads, bridges, [h for h in holes if h.kind == "pad"])
    owner = list(range(len(pads)))  # pads merged into another point at it
    for h in (h for h in holes if h.kind == "pad"):  # one through-hole pad, not two blobs
        c = Point(h.x, h.y)
        both = [
            i
            for i, p in enumerate(pads)
            if owner[i] == i and p.poly.distance(c) <= h.diameter / 2 + 3
        ]
        if both:
            merged = union_all([pads[i].poly for i in both]).convex_hull
            assert isinstance(merged, Polygon)
            for i in both[1:]:
                owner[i] = both[0]
            pads[both[0]] = _Pad(_blob(merged, None), merged)
    keep = [i for i in range(len(pads)) if owner[i] == i]
    index = {old: new for new, old in enumerate(keep)}
    kept_bridges = []
    for i, j, m, bside in bridges:  # a bridge on a merged blob now joins the merged pads
        a, b = index[owner[i]], index[owner[j]]
        if a != b:
            kept_bridges.append((a, b, m, bside))
    return [pads[i] for i in keep], kept_bridges


def _split_by_holes(
    pads: list[_Pad], bridges: list[Bridge], holes: Sequence[Hole]
) -> tuple[list[_Pad], list[Bridge]]:
    """A blob over two or more pad holes is solder joining them: one pad per hole, plus bridges."""
    out: list[_Pad] = []
    new_index: dict[int, int] = {}
    extra: list[Bridge] = []
    for i, pad in enumerate(pads):
        inside = [h for h in holes if pad.poly.distance(Point(h.x, h.y)) <= h.diameter / 2 + 3]
        if len(inside) < 2:
            new_index[i] = len(out)
            out.append(pad)
            continue
        cells = []
        for h in inside:
            gap = min(math.dist((h.x, h.y), (o.x, o.y)) for o in inside if o is not h)
            cell = pad.poly.intersection(Point(h.x, h.y).buffer(gap / 2 - 4))  # room for a cut
            if isinstance(cell, Polygon) and not cell.is_empty:
                cells.append(cell)
        if len(cells) < 2:
            new_index[i] = len(out)
            out.append(pad)
            continue
        start = len(out)
        new_index[i] = start
        out.extend(_Pad(_blob(c, pad.blob.side), c) for c in cells)
        full = pad.poly.buffer(_SHRINK + 0.5)  # the blob was shrunk; the solder is wider
        on: Side = pad.blob.side or "bottom"  # blobs are per side until through-holes merge
        for a in range(start, len(out)):
            for b in range(a + 1, len(out)):
                neck = _neck(full, out[a].poly, out[b].poly)
                if neck is not None:
                    extra.append((a, b, neck, on))
    moved = [(new_index[i], new_index[j], m, bs) for i, j, m, bs in bridges]
    return out, moved + extra


def _disk(px: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))


def _bodies(a: Aligned, side: Side) -> list[Polygon]:
    pop = cv2.cvtColor(a.images[side], cv2.COLOR_RGB2LAB).astype(np.float32)
    bare = cv2.cvtColor(a.images[f"bare_{side}"], cv2.COLOR_RGB2LAB).astype(np.float32)
    inside = cv2.erode(geom_to_mask(a, a.outline), _disk(3))
    holes = union_all([Point(x, y).buffer(d / 2 + 4) for x, y, d in a.holes])
    inside[geom_to_mask(a, holes) > 0] = 0  # a bright hole edge, slightly misaligned, is no body
    distance = np.linalg.norm(pop - bare, axis=2)
    mask = ((distance > _BODY_DIFF) & (inside > 0)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _disk(2))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _disk(4))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask, contours, -1, 255, thickness=cv2.FILLED)
    return _pieces(mask_to_geom(a, mask), _MIN_BODY)


def _gray_in(a: Aligned, side: Side, area: BaseGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Grey values and their frame positions inside an area of the populated scan."""
    rows, cols = np.nonzero(geom_to_mask(a, area))
    gray = cv2.cvtColor(a.images[side], cv2.COLOR_RGB2GRAY)
    return gray[rows, cols].astype(np.float32), px_to_frame(a, cols, rows)


def _dot(a: Aligned, side: Side, body: Polygon) -> tuple[float, float] | None:
    """A small bright round mark inside the body (pin-1 dot)."""
    inner = body.buffer(-3)
    if inner.is_empty:
        return None
    mask = geom_to_mask(a, inner)
    gray = cv2.cvtColor(a.images[side], cv2.COLOR_RGB2GRAY)
    level = max(170.0, float(np.median(gray[mask > 0])) + 60)
    holes = union_all([Point(x, y).buffer(d / 2 + 3) for x, y, d in a.holes])
    mask[geom_to_mask(a, holes) > 0] = 0  # a hole showing through is not a mark
    bright = ((gray > level) & (mask > 0)).astype(np.uint8) * 255
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    lit = bright > 0
    rect = body.minimum_rotated_rectangle
    xs, ys = rect.exterior.coords.xy
    short = min(
        math.dist((xs[0], ys[0]), (xs[1], ys[1])), math.dist((xs[1], ys[1]), (xs[2], ys[2]))
    )
    best: tuple[float, tuple[float, float]] | None = None
    for c in contours:
        area, per = cv2.contourArea(c), cv2.arcLength(c, True)
        if per == 0 or area == 0:
            continue
        round_ = 4 * math.pi * area / per**2
        d = 2 * math.sqrt(area / math.pi) / a.px_per_mil
        inside = np.zeros(bright.shape, np.uint8)
        cv2.drawContours(inside, [c], -1, 1, thickness=cv2.FILLED)
        filled = float(lit[inside > 0].mean())  # a dot is solid; the "0" of a marking is a ring
        if round_ > 0.6 and filled > 0.85 and 0.05 * short <= d <= 0.45 * short:
            m = cv2.moments(c)
            centre = px_to_frame(
                a, np.array([m["m10"] / m["m00"]]), np.array([m["m01"] / m["m00"]])
            )
            if best is None or round_ > best[0]:
                best = (round_, (float(centre[0, 0]), float(centre[0, 1])))
    return best[1] if best else None


def _band(
    a: Aligned, side: Side, body: Polygon, pads: Sequence[PadBlob]
) -> tuple[float, float] | None:
    """The pad nearer a stripe across the body (cathode band), if the stripe is in one half only."""
    values, pts = _gray_in(a, side, body.buffer(-2))
    if len(values) < 40:
        return None
    p0, p1 = np.array([pads[0].x, pads[0].y]), np.array([pads[1].x, pads[1].y])
    t = (pts - p0) @ (p1 - p0) / float((p1 - p0) @ (p1 - p0))
    edges = np.linspace(float(t.min()), float(t.max()), 25)
    which = np.clip(np.digitize(t, edges) - 1, 0, 23)
    counts = np.bincount(which, minlength=24)
    means = np.bincount(which, weights=values, minlength=24) / np.maximum(counts, 1)
    med = float(np.median(values))
    stripe = [
        (edges[k] + edges[k + 1]) / 2
        for k in range(24)
        if counts[k] and abs(means[k] - med) > _BAND_DIFF
    ]
    middle = (float(t.min()) + float(t.max())) / 2
    if not stripe or (min(stripe) < middle < max(stripe)):
        return None
    end = pads[0] if max(stripe) < middle else pads[1]
    return end.x, end.y


def _square_pad(pads: Sequence[_Pad]) -> tuple[float, float] | None:
    """Through-hole pin 1 is the one square pad among round ones."""
    if len(pads) < 2 or any(p.blob.side is not None for p in pads):
        return None
    square = [p for p in pads if p.poly.area / p.poly.minimum_rotated_rectangle.area > 0.9]
    return (square[0].blob.x, square[0].blob.y) if len(square) == 1 else None


def _owner(pad: _Pad, bodies: Sequence[tuple[Side, Polygon]]) -> int | None:
    """Nearest body on the pad's side; else a body on the other side directly above the pad."""
    near = [
        (pad.poly.distance(b), -pad.poly.intersection(b).area, k)
        for k, (side, b) in enumerate(bodies)
        if pad.blob.side in (side, None) and pad.poly.distance(b) <= _REACH
    ]
    if near:
        return min(near)[2]
    centre = Point(pad.blob.x, pad.blob.y)  # a pad beneath a body on the other side (edge fingers)
    under = [k for k, (_, b) in enumerate(bodies) if b.buffer(10).contains(centre)]
    return under[0] if under else None


def _number(
    blobs: Sequence[PadBlob], package: str, pin1: tuple[float, float] | None, side: Side
) -> tuple[str, ...] | None:
    """Pad numbers by package convention; an unrecognised package has none to follow."""
    if package.startswith("UNKNOWN"):
        return None
    return number_pads(blobs, package, pin1, side)


def find_parts(
    a: Aligned, cu: CopperResult, holes: Sequence[Hole], footprints: Sequence[Footprint]
) -> tuple[FoundPart, ...]:
    """Every body with the pads it owns, named, with pin numbers where pin 1 can be placed."""
    return find_parts_and_loose(a, cu, holes, footprints)[0]


def find_parts_and_loose(
    a: Aligned, cu: CopperResult, holes: Sequence[Hole], footprints: Sequence[Footprint]
) -> tuple[tuple[FoundPart, ...], tuple[Loose, ...]]:
    """find_parts, plus what fits no part: bodies without pads, and pads without a body."""
    pads, bridges = _pads(cu, holes)
    bodies = [(side, b) for side in _SIDES for b in _bodies(a, side)]
    owned: dict[int, list[int]] = {}
    for i, pad in enumerate(pads):
        k = _owner(pad, bodies)
        if k is not None:
            owned.setdefault(k, []).append(i)
    parts: list[FoundPart] = []
    for k, idx in sorted(owned.items()):
        side, body = bodies[k]
        mine = [pads[i] for i in idx]
        blobs = [p.blob for p in mine]
        package = classify(blobs)
        if len(blobs) == 2:
            pin1 = _band(a, side, body, blobs)
        else:
            pin1 = _dot(a, side, body) or _square_pad(mine)
        lib = match_footprints(blobs, footprints, side, pin1) if footprints else None
        if lib is not None:
            footprint, numbers = lib
        else:
            footprint, numbers = package, _number(blobs, package, pin1, side)
        local = {i: n for n, i in enumerate(idx)}
        own_bridges = tuple(
            (local[i], local[j], m, bs) for i, j, m, bs in bridges if i in local and j in local
        )
        parts.append(
            FoundPart(
                body, side, tuple(blobs), package, footprint, numbers, pin1 is not None, own_bridges
            )
        )
    free = [i for i in range(len(pads)) if not any(i in v for v in owned.values())]
    loose = [("body", bodies[k][1]) for k in range(len(bodies)) if k not in owned]
    loose += [("pads", g) for g in _clusters([pads[i] for i in free], pads)]
    logger.debug("%d parts, %d free pads, %d loose", len(parts), len(free), len(loose))
    return tuple(parts), tuple(loose)


def _clusters(free: Sequence[_Pad], every: Sequence[_Pad]) -> list[BaseGeometry]:
    """Free pads that look like pins of a part whose body was not seen.

    That is two or more free pads close together, or one free pad near a pad of about its own
    size (a sibling pin taken by a neighbouring part). A lone free pad is a test point.
    """

    def sibling(p: _Pad) -> bool:
        return any(
            q is not p
            and p.poly.distance(q.poly) <= _NEIGHBOURS
            and abs(q.blob.w - p.blob.w) <= 0.2 * p.blob.w
            and abs(q.blob.h - p.blob.h) <= 0.2 * p.blob.h
            for q in every
        )

    grown = _pieces(union_all([p.poly.buffer(_NEIGHBOURS / 2) for p in free]))
    out = []
    for g in grown:
        inside = [p for p in free if g.intersects(p.poly)]
        if len(inside) >= 2 or any(sibling(p) for p in inside):
            out.append(union_all([p.poly for p in inside]))
    return out
