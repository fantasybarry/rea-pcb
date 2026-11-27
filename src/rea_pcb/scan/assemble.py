"""Scans -> schematic-grade PcbModel, plus the few things a person has to answer.

observe() does all the image work once; build() turns it into a model with a person's answers,
so answering and rebuilding is cheap. Every uncertain area that would join two otherwise separate
nets becomes one probe ("measure A to B"); areas that touch one net are simply kept.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from shapely import STRtree, union_all
from shapely.geometry import GeometryCollection, MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry

from rea_pcb.copper import find_groups
from rea_pcb.model import Groups, PadKey
from rea_pcb.names import _pad_sort_key
from rea_pcb.pcb_model import (
    PadGeom,
    PartGeom,
    PcbModel,
    Side,
    ViaGeom,
    board_from_model,
    pad_polygon,
)
from rea_pcb.scan.align import Aligned, align
from rea_pcb.scan.copper_img import CopperResult, find_copper
from rea_pcb.scan.holes import Hole, find_holes
from rea_pcb.scan.ocr import assign_designators, read_markings, read_text
from rea_pcb.scan.packages import load_pcblib, number_pads
from rea_pcb.scan.parts_img import FoundPart, find_parts
from rea_pcb.scan.scan_io import Calibration, load_scans
from rea_pcb.symbols import UNMEASURED

logger = logging.getLogger(__name__)

FlagKind = Literal["pin1", "marking", "probe", "rescan", "bridge"]
_MARKING_SCORE = 0.8  # weaker readings of a 3+ pad part's marking are asked
_VIA_RING = 6.0  # mils of copper assumed around a via hole
_SIDES: tuple[Side, Side] = ("top", "bottom")


@dataclass(frozen=True)
class Flag:
    """One thing for a person: id, what kind, which parts, what to do, where (frame mils box)."""

    id: int
    kind: FlagKind
    refs: tuple[str, ...]
    text: str
    box: tuple[float, float, float, float]
    probe: tuple[PadKey, PadKey] | None


@dataclass(frozen=True)
class ScanAnswers:
    """A person's answers: quarter turns of pin numbering, part fields, probe results."""

    turns: Mapping[str, int]
    parts: Mapping[str, Mapping[str, str]]
    probes: Mapping[str, bool]


@dataclass(frozen=True)
class Observation:
    """Everything read from the five scans, before any answer is applied."""

    aligned: Aligned
    copper: CopperResult
    holes: tuple[Hole, ...]
    parts: tuple[FoundPart, ...]
    refs: tuple[tuple[str, bool], ...]
    marks: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class ScanResult:
    """The model to write, the open questions, and what the app decided by itself."""

    model: PcbModel
    flags: tuple[Flag, ...]
    assigned: tuple[str, ...]
    unmeasured: tuple[str, ...]


def observe(
    folder: Path, cal: Calibration, pcblibs: Sequence[Path], dpi: float | None = None
) -> Observation:
    """Read the five scans of one board (raises BoardError for the spec's stops)."""
    a = align(load_scans(folder, dpi), cal)
    cu = find_copper(a)
    holes = find_holes(a, cu)
    footprints = tuple(f for lib in pcblibs for f in load_pcblib(lib))
    parts = find_parts(a, cu, holes, footprints)
    hits = read_text(a, "top") + read_text(a, "bottom")
    return Observation(
        a, cu, holes, parts, assign_designators(a, parts, hits), read_markings(a, parts)
    )


def load_scan_answers(path: Path | None) -> ScanAnswers:
    """Read an answers file; a missing path means no answers yet."""
    if path is None or not Path(path).exists():
        return ScanAnswers({}, {}, {})
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    turns, parts, probes = (
        raw.get(k, {}) if isinstance(raw, dict) else None for k in ("turns", "parts", "probes")
    )
    if not all(isinstance(v, dict) for v in (turns, parts, probes)):
        raise ValueError(f"{path}: turns, parts and probes must be JSON objects")
    assert isinstance(turns, dict) and isinstance(parts, dict) and isinstance(probes, dict)
    if any(v not in (0, 90, 180, 270) for v in turns.values()):
        raise ValueError(f"{path}: turns are 0, 90, 180 or 270")
    return ScanAnswers(
        {str(k): int(v) for k, v in turns.items()},
        {str(k): {str(f): str(x) for f, x in v.items()} for k, v in parts.items()},
        {str(k): bool(v) for k, v in probes.items()},
    )


def _pieces(geom: BaseGeometry) -> list[Polygon]:
    if isinstance(geom, Polygon):
        return [geom] if not geom.is_empty else []
    if isinstance(geom, MultiPolygon | GeometryCollection):
        return [p for g in geom.geoms for p in _pieces(g)]
    return []


def _turned(
    point: tuple[float, float], centre: tuple[float, float], turn: int, side: Side
) -> tuple[float, float]:
    """Turn a point about the centre by `turn` degrees counter-clockwise, seen from its side."""
    mirror = -1.0 if side == "bottom" else 1.0
    dx, dy = (point[0] - centre[0]) * mirror, point[1] - centre[1]
    a = math.radians(turn)
    rx, ry = dx * math.cos(a) - dy * math.sin(a), dx * math.sin(a) + dy * math.cos(a)
    return centre[0] + rx * mirror, centre[1] + ry


def _numbers(found: FoundPart, turn: int) -> tuple[tuple[str, ...], bool]:
    """(pad numbers, guessed). A guess starts at the top-left corner seen from the part's side."""
    pads = found.pads
    centre = (float(np.mean([p.x for p in pads])), float(np.mean([p.y for p in pads])))
    if found.numbers is not None and turn == 0:
        return found.numbers, False
    if found.numbers is not None:
        one = pads[found.numbers.index("1")]
        start = _turned((one.x, one.y), centre, turn, found.side)
    else:
        corner = (centre[0] + (1000.0 if found.side == "bottom" else -1000.0), centre[1] + 1000.0)
        start = _turned(corner, centre, turn, found.side)
    numbers = number_pads(pads, found.package, start, found.side)
    if numbers is None:  # no convention applies: count outward from the start point
        order = sorted(range(len(pads)), key=lambda i: math.dist(start, (pads[i].x, pads[i].y)))
        numbers = tuple(str(order.index(i) + 1) for i in range(len(pads)))
    return numbers, found.numbers is None


def _part_geom(
    found: FoundPart, ref: str, comment: str, numbers: Sequence[str], holes: Sequence[Hole]
) -> PartGeom:
    pads = []
    for blob, number in zip(found.pads, numbers, strict=True):
        hole = 0.0
        if blob.side is None:
            nearest = min(
                (h for h in holes if h.kind == "pad"),
                key=lambda h: math.dist((h.x, h.y), (blob.x, blob.y)),
                default=None,
            )
            hole = nearest.diameter if nearest else 0.0
        pads.append(
            PadGeom(number, blob.x, blob.y, blob.w, blob.h, blob.angle, False, blob.side, hole)
        )
    c = found.body.centroid
    return PartGeom(ref, comment, found.footprint, found.side, c.x, c.y, 0.0, tuple(pads))


def _is_ic(found: FoundPart) -> bool:
    """3+ pads on one side and not a header: its printed part number is worth asking for."""
    one_side = len({p.side for p in found.pads}) == 1
    return len(found.pads) >= 3 and one_side and not found.package.startswith("HDR")


def _first(group: frozenset[PadKey]) -> PadKey:
    return min(group, key=_pad_sort_key)


def _key(a: PadKey, b: PadKey) -> str:
    return "|".join(f"{r}.{n}" for r, n in sorted((a, b), key=_pad_sort_key))


def _joins(
    model: PcbModel, side: Side, geom: BaseGeometry, groups: Groups
) -> list[frozenset[PadKey]]:
    """Groups of `groups` that adding geom to one side would join (empty: it joins nothing)."""
    copper = dict(model.copper)
    copper[side] = union_all([copper[side], geom])
    after = find_groups(
        board_from_model(PcbModel(model.name, model.outline, model.parts, copper, model.vias))
    )
    for g in after:
        merged = [old for old in groups if old <= g]
        if len(merged) >= 2:
            return sorted(merged, key=_first)
    return []


_Raised = tuple[FlagKind, tuple[str, ...], str, BaseGeometry, tuple[PadKey, PadKey] | None]
_ORDER = {"rescan": 0, "pin1": 1, "marking": 2, "bridge": 3, "probe": 4}


def _ask(kind: FlagKind, ref: str = "", text: str = "", key: str = "") -> str:
    """What the person is asked to do, with the answers-file entry that settles it."""
    if kind == "rescan":
        return f"{ref}: copper is not visible through the solder mask; strip it, rescan bare_{ref}"
    if kind == "pin1":
        return (
            f"{ref}: pin 1 not visible; numbered from the top-left corner as a guess. "
            f'If wrong, answer turns {{"{ref}": 90, 180 or 270}}'
        )
    if kind == "marking":
        entry = f'{{"{ref}": {{"comment": ...}}}}'
        return f'{ref}: marking unreadable (read "{text}"); answer parts {entry}'
    what = "Solder joins" if kind == "bridge" else "Unclear copper between"
    a, b = key.split("|")
    return f'{what} {a} and {b}: measure with a meter, answer probes {{"{key}": true or false}}'


def _parts(obs: Observation, answers: ScanAnswers, flags: list[_Raised]) -> list[PartGeom]:
    parts = []
    for found, (ref, _), (text, score) in zip(obs.parts, obs.refs, obs.marks, strict=True):
        numbers, guessed = _numbers(found, answers.turns.get(ref, 0))
        if guessed and ref not in answers.turns:
            flags.append(("pin1", (ref,), _ask("pin1", ref), found.body, None))
        if _is_ic(found) and ref not in answers.parts and score < _MARKING_SCORE:
            flags.append(("marking", (ref,), _ask("marking", ref, text), found.body, None))
        comment = answers.parts.get(ref, {}).get("comment", text)
        parts.append(_part_geom(found, ref, comment, numbers, obs.holes))
    return parts


def _copper(
    obs: Observation,
    parts: Sequence[PartGeom],
    vias: tuple[ViaGeom, ...],
    answers: ScanAnswers,
    flags: list[_Raised],
) -> dict[Side, BaseGeometry]:
    """Settled copper plus every unclear area: kept, dropped, or asked about."""
    a, cu = obs.aligned, obs.copper
    Candidate = tuple[FlagKind, Side, BaseGeometry, bool, tuple[PadKey, PadKey] | None]
    candidates: list[Candidate] = []
    for found, part in zip(obs.parts, parts, strict=True):
        for i, j, metal in found.bridges:  # solder left after desoldering: off unless measured
            joined = ((part.ref, part.pads[i].number), (part.ref, part.pads[j].number))
            candidates.append(("bridge", found.pads[i].side or found.side, metal, False, joined))
    for side in (s for s in _SIDES if s not in cu.rescan):
        # pieces a hair apart are one unclear area (a faint trace breaks up): test them together
        areas = _pieces(union_all([p.buffer(1.0) for p in _pieces(cu.uncertain[side])]))
        candidates.extend(("probe", side, area, True, None) for area in areas)
    removed = {s: union_all([g for _, gs, g, _, _ in candidates if gs == s]) for s in _SIDES}
    base: dict[Side, BaseGeometry] = {s: cu.copper[s].difference(removed[s]) for s in _SIDES}
    pessimistic = PcbModel(a.name, a.outline, tuple(parts), base, vias)
    groups = find_groups(board_from_model(pessimistic))
    things = {
        s: STRtree(
            [
                *_pieces(base[s]),
                *(pad_polygon(p) for q in parts for p in q.pads if p.side in (s, None)),
                *(Point(v.x, v.y).buffer(v.diameter / 2) for v in vias),
            ]
        )
        for s in _SIDES
    }
    final: dict[Side, list[BaseGeometry]] = {s: [base[s]] for s in _SIDES}
    for kind, side, geom, default, pair in candidates:
        touching = len(things[side].query(geom, predicate="intersects"))
        merged = _joins(pessimistic, side, geom, groups) if touching >= 2 else []
        if not merged:
            final[side].append(geom)  # joins nothing: harmless either way, keep it
            continue
        a_key, b_key = pair if pair is not None else (_first(merged[0]), _first(merged[1]))
        key = _key(a_key, b_key)
        answer = answers.probes.get(key)
        if default if answer is None else answer:
            final[side].append(geom)
        if answer is None:
            refs = tuple(sorted({a_key[0], b_key[0]}))
            flags.append((kind, refs, _ask(kind, key=key), geom, (a_key, b_key)))
    return {s: union_all(final[s]) for s in _SIDES}


def build(obs: Observation, answers: ScanAnswers) -> ScanResult:
    """The model and its open questions, with every answer so far applied."""
    a = obs.aligned
    flags: list[_Raised] = [
        ("rescan", (), _ask("rescan", s), a.outline, None) for s in obs.copper.rescan
    ]
    parts = _parts(obs, answers, flags)
    vias = tuple(
        ViaGeom(h.x, h.y, h.diameter + 2 * _VIA_RING, h.diameter)
        for h in obs.holes
        if h.kind == "via"
    )
    model = PcbModel(
        a.name, a.outline, tuple(parts), _copper(obs, parts, vias, answers, flags), vias
    )
    flags.sort(key=lambda f: (_ORDER[f[0]], f[1], f[2]))
    done = []
    for i, (kind, refs, text, geom, probe) in enumerate(flags, start=1):
        x0, y0, x1, y1 = geom.bounds
        done.append(Flag(i, kind, refs, text, (x0, y0, x1, y1), probe))
    assigned = tuple(ref for ref, auto in obs.refs if auto)
    unmeasured = tuple(p.ref for p in parts if p.comment == UNMEASURED)
    logger.info("%s: %d parts, %d flags", a.name, len(parts), len(done))
    return ScanResult(model, tuple(done), assigned, unmeasured)


def scan_board(
    folder: Path,
    cal: Calibration,
    pcblibs: Sequence[Path],
    answers: ScanAnswers,
    dpi: float | None = None,
) -> ScanResult:
    """observe() then build(): five scans to a model and its questions."""
    return build(observe(folder, cal, pcblibs, dpi), answers)
