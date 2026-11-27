"""Package names and pin numbers from pad patterns, and matching to team footprints.

Pad coordinates are frame mils (top view). Numbering is done "as seen from the part's own side":
bottom-side parts are mirrored first, so IC pins run counter-clockwise from pin 1 as on a datasheet.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rea_pcb.pcb_model import Side

logger = logging.getLogger(__name__)

CATHODE_PAD = "1"  # ponytail: team convention assumed; confirm against the team's diode footprints
_MATCH_MILS = 6.0  # a library pad centre must lie this close

# 2-pad parts: (name, centre distance range, across-axis pad size range), first match wins.
# ponytail: common IPC land patterns checked against HL1111_B1; team .PcbLib matches come first.
_TWO_PAD = (
    ("0402", (35, 50), (0, 40)),
    ("0603", (55, 70), (0, 50)),
    ("0805", (70, 95), (0, 70)),
    ("1206", (100, 130), (0, 75)),
    ("1210", (100, 130), (75, 130)),
    ("MINIMELF", (130, 150), (45, 80)),
    ("SOD123", (140, 170), (0, 60)),
    ("SMA", (150, 180), (60, 75)),
    ("SMB", (160, 195), (75, 100)),
    ("MELF", (185, 220), (100, 140)),
    ("2512", (220, 270), (100, 160)),
)
_POLAR = frozenset({"MINIMELF", "SOD123", "SMA", "SMB", "MELF"})
_ROW_PITCH = (("SOP", 50.0), ("TSSOP", 25.6), ("DIP", 100.0))


@dataclass(frozen=True)
class PadBlob:
    """A pad seen in the scans: centre, size along/across `angle` (degrees), side (None = THT)."""

    x: float
    y: float
    w: float
    h: float
    angle: float
    side: Side | None
    round: bool = False  # a circle or an oblong with round ends


@dataclass(frozen=True)
class Footprint:
    """A team footprint: name and pads as (number, x, y) relative to its origin, top view."""

    name: str
    pads: tuple[tuple[str, float, float], ...]


def _centres(pads: Sequence[PadBlob]) -> np.ndarray:
    return np.array([(p.x, p.y) for p in pads], float)


def _axis(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors along and across the main direction of the points."""
    centred = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    along = vt[0] if len(vt) else np.array([1.0, 0.0])
    return along, np.array([-along[1], along[0]])


def _across_size(p: PadBlob, along: np.ndarray) -> float:
    a = math.radians(p.angle)
    return p.h if abs(math.cos(a) * along[0] + math.sin(a) * along[1]) > 0.7 else p.w


def _rows(pts: np.ndarray, across: np.ndarray, tol: float = 10.0) -> list[list[int]]:
    """Group point indices into rows by their offset across the main direction."""
    offs = pts @ across
    rows: list[list[int]] = []
    for i in np.argsort(offs):
        if rows and abs(offs[i] - offs[rows[-1][-1]]) < tol:
            rows[-1].append(int(i))
        else:
            rows.append([int(i)])
    return rows


def _two_rows(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[list[int]]] | None:
    """(along, across, rows) when the points form two equal rows of two or more, else None."""
    a, b = _axis(pts)
    for along, across in ((a, b), (b, a)):
        rows = _rows(pts, across)
        if len(rows) == 2 and len(rows[0]) == len(rows[1]) >= 2:
            return along, across, rows
    return None


def _one_row(pts: np.ndarray) -> bool:
    _, across = _axis(pts)
    return len(pts) >= 3 and len(_rows(pts, across)) == 1


def _near(value: float, target: float, rel: float = 0.15) -> bool:
    return abs(value - target) <= rel * target


def classify(pads: Sequence[PadBlob]) -> str:
    """Name the package from pad count, pitch and size; UNKNOWN_<n>PAD when nothing fits."""
    n = len(pads)
    pts = _centres(pads)
    if n == 2:
        d = float(np.linalg.norm(pts[1] - pts[0]))
        along = (pts[1] - pts[0]) / d
        across = max(_across_size(p, along) for p in pads)
        for name, (d0, d1), (s0, s1) in _TWO_PAD:
            if d0 <= d < d1 and s0 <= across < s1:
                return name
        return "UNKNOWN_2PAD"
    areas = np.array([p.w * p.h for p in pads])
    if n == 4:
        big = int(areas.argmax())
        rest = [i for i in range(4) if i != big]
        gaps = sorted(np.linalg.norm(pts[a] - pts[b]) for a in rest for b in rest if a < b)
        if (
            areas[big] > 2.5 * np.delete(areas, big).max()
            and _near(gaps[0], 90)
            and _near(gaps[1], 90)
        ):
            return "SOT223"
    if n == 3:
        sides = sorted(
            float(np.linalg.norm(pts[a] - pts[b])) for a in range(3) for b in range(a + 1, 3)
        )
        if _near(sides[0], 75, 0.2) and _near(sides[1], sides[2], 0.05):
            return "SOT23"
    two = _two_rows(pts)
    if two is not None:
        row_dir, row_gap, rows = two
        pitch = float(np.median(np.diff(np.sort(pts[rows[0]] @ row_dir))))
        tht = all(p.side is None for p in pads)
        for name, target in _ROW_PITCH:
            if _near(pitch, target, 0.1) and (name == "DIP") == tht:
                spacing = abs(float((pts[rows[0][0]] - pts[rows[1][0]]) @ row_gap))
                if name == "DIP" and not (_near(spacing, 300, 0.1) or _near(spacing, 600, 0.1)):
                    return f"HDR2X{n // 2}"
                return f"{name}{n}"
    if _one_row(pts) and all(p.side is None for p in pads):
        line, _ = _axis(pts)
        pitch = float(np.median(np.diff(np.sort(pts @ line))))
        if _near(pitch, 100, 0.1):
            return f"HDR1X{n}"
    return f"UNKNOWN_{n}PAD"


def _view(pts: np.ndarray, side: Side) -> np.ndarray:
    """Frame (top view) to the part's own view: the bottom side is seen mirrored."""
    return pts * np.array([-1.0, 1.0]) if side == "bottom" else pts


def _start(pts: np.ndarray, pin1: tuple[float, float]) -> int:
    """Pin 1: the pad nearest the mark, among row ends when the pads form two rows."""
    candidates = list(range(len(pts)))
    if _one_row(pts):
        along, _ = _axis(pts)
        offs = pts @ along
        candidates = [int(offs.argmin()), int(offs.argmax())]
    two = None if _one_row(pts) else _two_rows(pts)
    if two is not None:
        along, _, rows = two
        candidates = [
            r[k]
            for r in rows
            for k in (int(np.argmin(pts[r] @ along)), int(np.argmax(pts[r] @ along)))
        ]
    dist = np.linalg.norm(pts[candidates] - np.array(pin1), axis=1)
    return candidates[int(dist.argmin())]


def _ccw_from(pts: np.ndarray, start: int) -> list[int]:
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    rel = (ang - ang[start]) % (2 * math.pi)
    return [int(i) for i in np.argsort(rel, kind="stable")]


def number_pads(
    pads: Sequence[PadBlob], package: str, pin1: tuple[float, float] | None, side: Side
) -> tuple[str, ...] | None:
    """Pad numbers in the order of `pads`, or None when pin 1 cannot be placed."""
    n = len(pads)
    if {p.side for p in pads} >= {"top", "bottom"}:
        return None  # pads on both sides (edge fingers): no convention to number them by
    pts = _view(_centres(pads), side)
    order: list[int]
    if package in ("SOT223", "SOT23"):
        lone = int(np.array([p.w * p.h for p in pads]).argmax()) if package == "SOT223" else None
        if lone is None:  # SOT23: the pad farthest from the other two
            lone = max(
                range(3), key=lambda i: sum(np.linalg.norm(pts[i] - pts[j]) for j in range(3))
            )
        row = [i for i in range(n) if i != lone]
        up = pts[lone] - pts[row].mean(axis=0)
        right = np.array([up[1], -up[0]])  # with the lone pad "up", pins run left to right
        order = sorted(row, key=lambda i: float(pts[i] @ right)) + [lone]
    elif n == 2:
        if pin1 is None:
            if package in _POLAR:
                return None
            order = sorted(range(2), key=lambda i: (round(pads[i].x), round(pads[i].y)))
        else:
            near = int(np.linalg.norm(_centres(pads) - np.array(pin1), axis=1).argmin())
            order = [near, 1 - near]
            if CATHODE_PAD != "1":
                order.reverse()
    else:
        if pin1 is None:
            return None
        start = _start(_centres(pads), pin1)
        two = _two_rows(pts)
        if package.startswith("HDR2X") and two is not None:
            along, _, rows = two
            mine = next(r for r in rows if start in r)
            other = next(r for r in rows if start not in r)
            key = (
                (lambda i: float(pts[i] @ along))
                if float(pts[start] @ along) <= float(np.median(pts[mine] @ along))
                else (lambda i: -float(pts[i] @ along))
            )
            order = [
                i
                for pair in zip(sorted(mine, key=key), sorted(other, key=key), strict=False)
                for i in pair
            ]
        elif _one_row(pts):
            along, _ = _axis(pts)
            sign = 1.0 if float(pts[start] @ along) <= float(np.median(pts @ along)) else -1.0
            order = sorted(range(n), key=lambda i: sign * float(pts[i] @ along))
        else:
            order = _ccw_from(pts, start)
    numbers = [""] * n
    for rank, i in enumerate(order, start=1):
        numbers[i] = str(rank)
    return tuple(numbers)


def match_footprints(
    pads: Sequence[PadBlob],
    footprints: Sequence[Footprint],
    side: Side,
    pin1: tuple[float, float] | None,
) -> tuple[str, tuple[str, ...] | None] | None:
    """The first library footprint whose pad centres all land on these pads, at a quarter turn.

    A symmetric footprint can fit at several turns with different numbers: the turn that puts
    library pin 1 at the pin-1 mark wins; with no mark the numbers stay unknown (None).
    """
    pts = _view(_centres(pads), side)
    centre = pts.mean(axis=0)
    first = None
    if pin1 is not None:
        first = int(np.linalg.norm(_centres(pads) - np.array(pin1), axis=1).argmin())
    for fp in footprints:
        if len(fp.pads) != len(pads):
            continue
        lib = np.array([(x, y) for _, x, y in fp.pads], float)
        lib -= lib.mean(axis=0)
        fits: list[tuple[str, ...]] = []
        for k in range(4):
            a = math.radians(90 * k)
            rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            placed = lib @ rot.T + centre
            d = np.linalg.norm(pts[:, None, :] - placed[None, :, :], axis=2)
            j = d.argmin(axis=1)
            if len(set(j.tolist())) == len(pads) and d[np.arange(len(pads)), j].max() < _MATCH_MILS:
                fits.append(tuple(fp.pads[int(i)][0] for i in j))
        if not fits:
            continue
        distinct = list(dict.fromkeys(fits))
        if len(distinct) == 1:
            return fp.name, distinct[0]
        marked = [f for f in distinct if first is not None and f[first] == "1"]
        return fp.name, marked[0] if len(marked) == 1 else None
    return None


def load_pcblib(path: Path) -> tuple[Footprint, ...]:
    """Footprints of a team .PcbLib (pad numbers and centres, mils)."""
    from altium_monkey import AltiumPcbLib

    lib = AltiumPcbLib.from_file(Path(path))
    out = []
    for fp in lib.footprints:
        pads = tuple((str(p.designator), p.x / 10000, p.y / 10000) for p in fp.pads)
        if pads:
            out.append(Footprint(str(fp.name), pads))
    logger.debug("%s: %d footprints", path, len(out))
    return tuple(out)
