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
from shapely import union_all
from shapely.geometry import GeometryCollection, MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry

from rea_pcb.model import PadKey
from rea_pcb.pcb_model import (
    PadGeom,
    PartGeom,
    PcbModel,
    Side,
    ViaGeom,
)
from rea_pcb.scan.align import Aligned, align
from rea_pcb.scan.copper_img import CopperResult, find_copper
from rea_pcb.scan.holes import Hole, find_holes
from rea_pcb.scan.ocr import assign_designators, read_markings, read_text
from rea_pcb.scan.packages import load_pcblib, number_pads
from rea_pcb.scan.parts_img import FoundPart, Loose, find_parts_and_loose
from rea_pcb.scan.probes import Unclear, settle
from rea_pcb.scan.scan_io import Calibration, load_scans
from rea_pcb.symbols import UNMEASURED

logger = logging.getLogger(__name__)

FlagKind = Literal["pin1", "marking", "probe", "rescan", "bridge", "undrawable", "loose"]
_MARKING_SCORE = 0.8  # weaker readings of a 3+ pad part's marking are asked
_POLAR_REFS = frozenset({"D", "LED", "ZD", "CR", "VD"})  # designators of polar 2-pad parts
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
    loose: tuple[Loose, ...] = ()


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
    parts, loose = find_parts_and_loose(a, cu, holes, footprints)
    hits = read_text(a, "top") + read_text(a, "bottom")
    return Observation(
        a, cu, holes, parts, assign_designators(a, parts, hits), read_markings(a, parts), loose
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


def _numbers(found: FoundPart, turn: int, ref: str) -> tuple[tuple[str, ...], bool]:
    """(pad numbers, guessed). A guess starts at the top-left corner seen from the part's side.

    A 2-pad part whose designator says it is polar (an LED in an 0805) counts as a guess unless
    its band was seen: its pad order says nothing about polarity.
    """
    pads = found.pads
    centre = (float(np.mean([p.x for p in pads])), float(np.mean([p.y for p in pads])))
    polar = len(pads) == 2 and not found.pin1_seen and ref.rstrip("0123456789") in _POLAR_REFS
    if found.numbers is not None and turn == 0:
        return found.numbers, polar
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
    return numbers, found.numbers is None or polar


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
            PadGeom(number, blob.x, blob.y, blob.w, blob.h, blob.angle, blob.round, blob.side, hole)
        )
    c = found.body.centroid
    return PartGeom(ref, comment, found.footprint, found.side, c.x, c.y, 0.0, tuple(pads))


def _is_ic(found: FoundPart) -> bool:
    """3+ pads on one side and not a header: its printed part number is worth asking for."""
    one_side = len({p.side for p in found.pads}) == 1
    return len(found.pads) >= 3 and one_side and not found.package.startswith("HDR")


_Raised = tuple[FlagKind, tuple[str, ...], str, BaseGeometry, tuple[PadKey, PadKey] | None]
_ORDER = {
    "rescan": 0,
    "loose": 1,
    "pin1": 2,
    "marking": 3,
    "undrawable": 4,
    "bridge": 5,
    "probe": 6,
}


def _ask(kind: FlagKind, ref: str = "", text: str = "", key: str = "") -> str:
    """What the person is asked to do, with the answers-file entry that settles it."""
    if kind == "rescan":
        return f"{ref}: copper is not visible through the solder mask; strip it, rescan bare_{ref}"
    if kind == "loose" and text == "body":
        return "A body with no pads: a part whose pads were not seen, or debris? Fix it in Altium"
    if kind == "loose":
        return "Pads that belong to no part (its body was not seen): add the part in Altium"
    if kind == "pin1":
        return (
            f"{ref}: pin 1 not visible; numbered from the top-left corner as a guess. "
            f'If wrong, answer turns {{"{ref}": 90, 180 or 270}}'
        )
    if kind == "marking":
        entry = f'{{"{ref}": {{"comment": ...}}}}'
        return f'{ref}: marking unreadable (read "{text}"); answer parts {entry}'
    a, b = key.split("|")
    if kind == "undrawable":
        return f"{a} and {b} measured connected, but no unclear copper joins them: draw it by hand"
    what = "Solder joins" if kind == "bridge" else "Unclear copper between"
    return f'{what} {a} and {b}: measure with a meter, answer probes {{"{key}": true or false}}'


def _extent(found: FoundPart) -> BaseGeometry:
    """The part as a person should see it in the flag picture: body and every pad."""
    return union_all([found.body, *(Point(p.x, p.y).buffer(max(p.w, p.h) / 2) for p in found.pads)])


def _parts(obs: Observation, answers: ScanAnswers, flags: list[_Raised]) -> list[PartGeom]:
    parts = []
    for found, (ref, _), (text, score) in zip(obs.parts, obs.refs, obs.marks, strict=True):
        numbers, guessed = _numbers(found, answers.turns.get(ref, 0), ref)
        if guessed and ref not in answers.turns:
            flags.append(("pin1", (ref,), _ask("pin1", ref), _extent(found), None))
        if _is_ic(found) and ref not in answers.parts and score < _MARKING_SCORE:
            flags.append(("marking", (ref,), _ask("marking", ref, text), _extent(found), None))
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
    """Settled copper plus the unclear areas the answers allow; open questions become flags."""
    cu = obs.copper
    unclear: list[Unclear] = []
    for found, part in zip(obs.parts, parts, strict=True):
        for i, j, metal, on in found.bridges:  # solder left after desoldering: off unless measured
            joined = ((part.ref, part.pads[i].number), (part.ref, part.pads[j].number))
            unclear.append(Unclear("bridge", on, metal, False, joined))
    for side in (s for s in _SIDES if s not in cu.rescan):
        # pieces a hair apart are one unclear area (a faint trace breaks up)
        areas = _pieces(union_all([p.buffer(1.0) for p in _pieces(cu.uncertain[side])]))
        unclear.extend(Unclear("probe", side, area, True, None) for area in areas)
    removed = {s: union_all([u.geom for u in unclear if u.side == s]) for s in _SIDES}
    base: dict[Side, BaseGeometry] = {s: cu.copper[s].difference(removed[s]) for s in _SIDES}
    copper, questions = settle(base, unclear, parts, vias, answers.probes)
    for q in questions:
        refs = tuple(sorted({q.pads[0][0], q.pads[1][0]}))
        flags.append((q.kind, refs, _ask(q.kind, key=q.key), q.geom, q.pads))
    return copper


def build(obs: Observation, answers: ScanAnswers) -> ScanResult:
    """The model and its open questions, with every answer so far applied."""
    a = obs.aligned
    flags: list[_Raised] = [
        ("rescan", (), _ask("rescan", s), a.outline, None) for s in obs.copper.rescan
    ]
    for what, geom in obs.loose:
        flags.append(("loose", (), _ask("loose", text=what), geom, None))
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
