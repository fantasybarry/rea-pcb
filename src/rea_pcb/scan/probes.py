"""Which unclear copper to ask about, and what a person's meter answers let us draw.

One graph holds the settled copper, the pads, the vias and the unclear areas. Unclear areas that
touch each other, or the same floating copper, are judged together as one cluster. A cluster that
would join two or more separate nets asks one question per net it would add to the first
("measure A to B"). Answers are applied greedily: an area is drawn unless it would join two nets
the meter said are apart. A measured connection that no subset of areas can draw is reported.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from shapely import STRtree, union_all
from shapely.geometry import GeometryCollection, MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry

from rea_pcb.model import PadKey
from rea_pcb.names import _pad_sort_key
from rea_pcb.pcb_model import PartGeom, Side, ViaGeom, pad_polygon

logger = logging.getLogger(__name__)

_SIDES: tuple[Side, Side] = ("top", "bottom")


@dataclass(frozen=True)
class Unclear:
    """Copper the image cannot settle: drawn by default or not, with the pads a bridge joins."""

    kind: Literal["probe", "bridge"]
    side: Side
    geom: BaseGeometry
    default: bool
    pads: tuple[PadKey, PadKey] | None


@dataclass(frozen=True)
class Question:
    """A measurement to make, or (undrawable) a measured connection the copper cannot show."""

    kind: Literal["probe", "bridge", "undrawable"]
    pads: tuple[PadKey, PadKey]
    key: str
    geom: BaseGeometry


def probe_key(a: PadKey, b: PadKey) -> str:
    """'U1.7|C2.1', in natural order, as used in the answers file."""
    return "|".join(f"{r}.{n}" for r, n in sorted((a, b), key=_pad_sort_key))


class _Union:
    def __init__(self) -> None:
        self.parent: dict[object, object] = {}

    def find(self, x: object) -> object:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a: object, b: object) -> None:
        self.parent[self.find(a)] = self.find(b)


def _pieces(geom: BaseGeometry) -> list[Polygon]:
    if isinstance(geom, Polygon):
        return [geom] if not geom.is_empty else []
    if isinstance(geom, MultiPolygon | GeometryCollection):
        return [p for g in geom.geoms for p in _pieces(g)]
    return []


def settle(
    base: Mapping[Side, BaseGeometry],
    unclear: Sequence[Unclear],
    parts: Sequence[PartGeom],
    vias: Sequence[ViaGeom],
    probes: Mapping[str, bool],
) -> tuple[dict[Side, BaseGeometry], list[Question]]:
    """Copper per side with the unclear areas the answers allow, and what is still to measure."""
    items: list[tuple[frozenset[Side], BaseGeometry, PadKey | None]] = []
    for side in _SIDES:
        items.extend((frozenset({side}), p, None) for p in _pieces(base[side]))
    for part in parts:
        for p in part.pads:
            sides = frozenset({p.side}) if p.side else frozenset(_SIDES)
            items.append((sides, pad_polygon(p), (part.ref, p.number)))
    items.extend((frozenset(_SIDES), Point(v.x, v.y).buffer(v.diameter / 2), None) for v in vias)
    fixed = len(items)
    items.extend((frozenset({u.side}), u.geom, None) for u in unclear)

    edges: set[tuple[int, int]] = set()
    for side in _SIDES:
        index = [i for i, (sides, _, _) in enumerate(items) if side in sides]
        if not index:
            continue
        tree = STRtree([items[i][1] for i in index])
        left, right = tree.query([items[i][1] for i in index], predicate="intersects")
        edges.update((index[a], index[b]) for a, b in zip(left, right, strict=True) if a < b)

    settled = _Union()  # the copper that is not in doubt
    for ia, ib in edges:
        if ia < fixed and ib < fixed:
            settled.join(ia, ib)
    pads_of: dict[object, set[PadKey]] = {}
    for i, (_, _, key) in enumerate(items[:fixed]):
        if key is not None:
            pads_of.setdefault(settled.find(i), set()).add(key)

    touched: dict[int, set[object]] = {u: set() for u in range(len(unclear))}
    clusters = _Union()  # unclear areas judged together: touching, or sharing floating copper
    for ia, ib in edges:
        ua, ub = ia - fixed, ib - fixed
        if ia >= fixed and ib >= fixed:
            clusters.join(("u", ua), ("u", ub))
        elif ib >= fixed:
            root = settled.find(ia)
            touched[ub].add(root)
            if root not in pads_of:
                clusters.join(("u", ub), ("float", root))
    members: dict[object, list[int]] = {}
    for u in range(len(unclear)):
        members.setdefault(clusters.find(("u", u)), []).append(u)

    drawn: dict[Side, list[BaseGeometry]] = {s: [base[s]] for s in _SIDES}
    questions: list[Question] = []
    for group in members.values():
        nets = sorted(
            {r for u in group for r in touched[u] if r in pads_of}, key=lambda r: _first(pads_of[r])
        )
        geom = union_all([unclear[u].geom for u in group])
        if len(nets) < 2:
            drawn_here = [u for u in group if unclear[u].default]
            for u in drawn_here:
                drawn[unclear[u].side].append(unclear[u].geom)
            continue
        hint = unclear[group[0]].pads if len(group) == 1 else None
        kind: Literal["probe", "bridge"] = (
            "bridge" if all(unclear[u].kind == "bridge" for u in group) else "probe"
        )
        pairs = []
        for other in nets[1:]:
            pa, pb = _first(pads_of[nets[0]]), _first(pads_of[other])
            if hint is not None and len(nets) == 2:
                pa, pb = hint
            pairs.append((nets[0], other, (pa, pb), probe_key(pa, pb)))
        answers = {key: probes.get(key) for _, _, _, key in pairs}
        apart = [(r0, r1) for r0, r1, _, key in pairs if answers[key] is False]
        joined = _Union()
        for r in {r for u in group for r in touched[u]}:
            joined.find(r)
        any_true = any(v is True for v in answers.values())
        for u in sorted(group, key=lambda u: -unclear[u].geom.area):
            if not (unclear[u].default or any_true):
                continue
            trial = {joined.find(r) for r in touched[u]}
            if any(joined.find(r0) in trial and joined.find(r1) in trial for r0, r1 in apart):
                continue  # would join nets the meter said are apart
            if any(joined.find(r0) == joined.find(r1) for r0, r1 in apart):
                continue
            for r in list(touched[u])[1:]:
                joined.join(next(iter(touched[u])), r)
            drawn[unclear[u].side].append(unclear[u].geom)
        for r0, r1, asked, pair_key in pairs:
            if answers[pair_key] is None:
                questions.append(Question(kind, asked, pair_key, geom))
            elif answers[pair_key] and joined.find(r0) != joined.find(r1):
                questions.append(Question("undrawable", asked, pair_key, geom))
    logger.debug("%d unclear areas, %d questions", len(unclear), len(questions))
    return {s: union_all(drawn[s]) for s in _SIDES}, questions


def _first(pads: set[PadKey]) -> PadKey:
    return min(pads, key=_pad_sort_key)
