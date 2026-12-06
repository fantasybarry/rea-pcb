"""Shared 2D bounding-box geometry, Altium text metrics, pin alleys, and SVG overlap auditing."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

Rect = tuple[int, int, int, int]
Point = tuple[int, int]
Segment = tuple[Point, Point]

_GND_EXACT = frozenset({"GND", "AGND", "DGND", "PGND", "VSS"})
_POWER_PREFIXES = ("GND", "VSS", "VCC", "VDD", "VIN", "VOUT", "+VS", "+3", "+5", "+12", "+24", "-")
_TEXT_TAG_RE = re.compile(r"<text([^>]*)>(.*?)</text>", re.S)
_ATTR_X_RE = re.compile(r'x="([0-9.-]+)"')
_ATTR_Y_RE = re.compile(r'y="([0-9.-]+)"')
_ATTR_FS_RE = re.compile(r'font-size="([0-9.-]+)')
_ATTR_ROT_RE = re.compile(r'rotate\(\s*([0-9.-]+)')


def is_gnd_name(name: str) -> bool:
    """Return True if net name is a ground rail."""
    u = name.strip().upper()
    return u in _GND_EXACT or u.startswith("GND") or u.endswith("GND")


def is_power_name(name: str) -> bool:
    """Return True if net name is a ground or power supply rail."""
    u = name.strip().upper()
    return is_gnd_name(u) or any(u.startswith(p) for p in _POWER_PREFIXES)


def boxes_overlap(a: Rect, b: Rect, margin: int = 0) -> bool:
    """Return True if two axis-aligned rectangles intersect (expanded by margin)."""
    return (
        a[0] - margin < b[2]
        and b[0] - margin < a[2]
        and a[1] - margin < b[3]
        and b[1] - margin < a[3]
    )


def text_width_mils(text: str, char_width: int = 60, cjk_width: int = 110) -> int:
    """Estimate rendered text width in mils (handles ASCII and CJK glyphs)."""
    if not text:
        return char_width
    return sum(cjk_width if ord(ch) > 127 else char_width for ch in text)


def _svg_width_mils(text: str, char_width: int = 55, cjk_width: int = 100) -> int:
    if not text:
        return char_width
    return sum(cjk_width if ord(ch) > 127 else char_width for ch in text)


def port_text_box(pt: Point, text: str, orient: int) -> Rect:
    """Return Altium-accurate bounding box (mils) for a power port's text and symbol."""
    w = max(_svg_width_mils(text), 170)
    gnd = is_gnd_name(text)
    x, y = pt
    if orient == 0:  # pointing right
        start = 220 if gnd else 120
        return (x + 90, y - 38, x + start + w + 35, y + 65)
    if orient == 2:  # pointing left
        start = 220 if gnd else 120
        return (x - start - w - 35, y - 38, x - 90, y + 65)
    if orient == 1:  # pointing up (BAR: +120..+210, GND: +220..+310)
        lo = 220 if gnd else 120
        return (x - w // 2 - 15, y + lo, x + w // 2 + 15, y + lo + 92)
    # orient == 3: pointing down (BAR: -180..-90, GND: -280..-190)
    hi = 185 if gnd else 85
    return (x - w // 2 - 15, y - hi - 95, x + w // 2 + 15, y - hi)


def label_text_box(pt: Point, text: str, rot: int) -> Rect:
    """Return Altium-accurate bounding box (mils) for a net label."""
    w = max(_svg_width_mils(text), 115)
    x, y = pt
    if rot == 2:  # BOTTOM_RIGHT (above wire, leftward)
        return (x - w - 25, y + 18, x + 5, y + 112)
    if rot == 4:  # TOP_LEFT (below wire, rightward)
        return (x - 5, y - 88, x + w + 25, y + 8)
    if rot == 6:  # TOP_RIGHT (below wire, leftward)
        return (x - w - 25, y - 88, x + 5, y + 8)
    # rot == 0: BOTTOM_LEFT (above wire, rightward)
    return (x - 5, y + 18, x + w + 25, y + 112)


def pin_alley_box(
    body_box: Rect,
    full: Rect,
    pts: Mapping[str, Point],
    ref: str,
    pad_to_net: Mapping[tuple[str, str], str],
) -> Rect:
    """Expand full box with required pin-stub/label/port alleys on every connected edge."""
    if not pts:
        return full
    bx1, by1, bx2, by2 = body_box
    fx1, fy1, fx2, fy2 = full
    cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
    sides: dict[str, list[tuple[int, str]]] = {"L": [], "R": [], "T": [], "B": []}
    for pin_num, (px, py) in pts.items():
        net = pad_to_net.get((ref, pin_num), "")
        if not net:
            continue
        dx, dy = px - cx, py - cy
        if abs(dx) >= abs(dy):
            sides["L" if dx < 0 else "R"].append((py, net))
        else:
            sides["B" if dy < 0 else "T"].append((px, net))

    def _h_pad(entries: Sequence[tuple[int, str]]) -> int:
        if not entries:
            return 0
        sigs = [(y, _svg_width_mils(n)) for y, n in entries if not is_power_name(n)]
        pwrs = [(y, _svg_width_mils(n)) for y, n in entries if is_power_name(n)]
        sig_w = max((w for _, w in sigs), default=0)
        pwr_w = max((w for _, w in pwrs), default=0)
        adj_mix = any(abs(sy - py) <= 100 for sy, _ in sigs for py, _ in pwrs)
        if adj_mix:
            return min(220 + sig_w + 220 + pwr_w, 2200)
        if sig_w:
            return min(200 + sig_w, 1500)
        return min(230 + pwr_w, 750)

    def _v_pad(entries: Sequence[tuple[int, str]]) -> int:
        if not entries:
            return 0
        if any(is_gnd_name(n) or not is_power_name(n) for _, n in entries):
            return 280
        return 210

    return (
        min(fx1, bx1 - _h_pad(sides["L"])),
        min(fy1, by1 - _v_pad(sides["B"])),
        max(fx2, bx2 + _h_pad(sides["R"])),
        max(fy2, by2 + _v_pad(sides["T"])),
    )


def inside_sheet(box: Rect, sheet: tuple[int, int]) -> bool:
    """Return True if box lies completely inside (0..sheet_w, 0..sheet_h)."""
    return box[0] >= 0 and box[1] >= 0 and box[2] <= sheet[0] and box[3] <= sheet[1]


def find_svg_text_overlaps(svg: str) -> tuple[str, ...]:
    """Parse rendered <text> elements from an Altium SVG and report overlapping pairs.

    Checks all schematic text (designators, comments, net labels, power ports) against
    each other and against symbol pin names/numbers, ignoring internal pin-to-pin pairs
    baked into untouched library symbols.
    """
    items: list[tuple[str, bool, float, float, float, float]] = []
    for m in _TEXT_TAG_RE.finditer(svg):
        attrs, content = m.groups()
        if not content.strip():
            continue
        xm = _ATTR_X_RE.search(attrs)
        ym = _ATTR_Y_RE.search(attrs)
        if not xm or not ym:
            continue
        x, y = float(xm.group(1)), float(ym.group(1))
        fm = _ATTR_FS_RE.search(attrs)
        fs = float(fm.group(1)) if fm else 9.0
        w = sum(fs * 1.0 if ord(ch) > 127 else fs * 0.55 for ch in content)
        # Symbol pin numbers/names use Times New Roman + #000000; placed annotations use
        # navy (#000080) or Arial (net labels & power ports).
        is_symbol_internal = (
            'font-family="Times New Roman"' in attrs and 'fill="#000000"' in attrs
        )
        rot_m = _ATTR_ROT_RE.search(attrs)
        if rot_m:
            angle = float(rot_m.group(1)) % 360.0
            if 45.0 < angle < 135.0:
                items.append((content, is_symbol_internal, x, y, x + fs, y + w))
            elif 225.0 < angle < 315.0:
                items.append((content, is_symbol_internal, x - fs, y - w, x, y))
            else:
                items.append((content, is_symbol_internal, x, y - fs, x + w, y))
        else:
            items.append((content, is_symbol_internal, x, y - fs, x + w, y))

    overlaps: list[str] = []
    for i in range(len(items)):
        c1, int1, ax1, ay1, ax2, ay2 = items[i]
        for j in range(i + 1, len(items)):
            c2, int2, bx1, by1, bx2, by2 = items[j]
            if int1 and int2:
                continue
            if ax1 < bx2 and bx1 < ax2 and ay1 < by2 and by1 < ay2:
                overlaps.append(
                    f"SVG text overlap: {c1!r} at ({ax1:.1f},{ay2:.1f}) "
                    f"with {c2!r} at ({bx1:.1f},{by2:.1f})"
                )
    return tuple(overlaps)


def merge_boxes(boxes: Sequence[Rect]) -> Rect:
    """Return the enclosing bounding box of a non-empty sequence of Rects."""
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def manhattan(a: Point, b: Point) -> int:
    """Return Manhattan distance in mils between two points."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def seg_bounds(seg: Segment) -> Rect:
    """Return the axis-aligned bounding box of a segment."""
    (x1, y1), (x2, y2) = seg
    return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


def exits_outward(pin: Point, other: Point, direction: Point) -> bool:
    """Return True if segment pin->other leaves pin strictly along its outward direction."""
    dx, dy = other[0] - pin[0], other[1] - pin[1]
    return (dx * direction[0] + dy * direction[1]) > 0 and (dx == 0 or dy == 0)


def point_on_seg(pt: Point, a: Point, b: Point) -> bool:
    """Return True if pt lies on the closed segment [a, b]."""
    px, py, (x1, y1), (x2, y2) = pt[0], pt[1], a, b
    if px < min(x1, x2) or px > max(x1, x2) or py < min(y1, y2) or py > max(y1, y2):
        return False
    return (x2 - x1) * (py - y1) == (y2 - y1) * (px - x1)


def segs_touch(s1: Segment, s2: Segment) -> bool:
    """Return True if two axis-aligned segments intersect or share any point."""
    (ax1, ay1), (ax2, ay2) = s1
    (bx1, by1), (bx2, by2) = s2
    return not (
        max(ax1, ax2) < min(bx1, bx2)
        or max(bx1, bx2) < min(ax1, ax2)
        or max(ay1, ay2) < min(by1, by2)
        or max(by1, by2) < min(ay1, ay2)
    )


def segs_conflict(s1: Segment, s2: Segment) -> bool:
    """Return True if two segments overlap collinearly or touch at any endpoint/T-junction.

    Strictly-interior perpendicular crossings return False (isolated in Altium schematics).
    """
    if not segs_touch(s1, s2):
        return False
    (ax1, ay1), (ax2, ay2) = s1
    (bx1, by1), (bx2, by2) = s2
    s1_v = ax1 == ax2
    s2_v = bx1 == bx2
    if s1_v == s2_v:
        return True
    if s1_v:
        vx, vy1, vy2 = ax1, min(ay1, ay2), max(ay1, ay2)
        hx1, hx2, hy = min(bx1, bx2), max(bx1, bx2), by1
    else:
        vx, vy1, vy2 = bx1, min(by1, by2), max(by1, by2)
        hx1, hx2, hy = min(ax1, ax2), max(ax1, ax2), ay1
    return not (hx1 < vx < hx2 and vy1 < hy < vy2)


def seg_intersects_box(a: Point, b: Point, rect: Rect, allowed: frozenset[Point]) -> bool:
    """Return True if orthogonal segment (a, b) touches or enters rect (ignoring allowed pins)."""
    x1, y1, x2, y2 = rect
    ax, ay, bx, by = a[0], a[1], b[0], b[1]
    if ax == bx:
        if ax < x1 or ax > x2:
            return False
        lo, hi = min(ay, by), max(ay, by)
        if hi < y1 or lo > y2:
            return False
        if (lo == y2 and (ax, y2) in allowed) or (hi == y1 and (ax, y1) in allowed):
            return False
        return not ((ax == x1 or ax == x2) and lo == hi and (ax, lo) in allowed)
    if ay == by:
        if ay < y1 or ay > y2:
            return False
        lo, hi = min(ax, bx), max(ax, bx)
        if hi < x1 or lo > x2:
            return False
        if (lo == x2 and (x2, ay) in allowed) or (hi == x1 and (x1, ay) in allowed):
            return False
        return not ((ay == y1 or ay == y2) and lo == hi and (lo, ay) in allowed)
    return True


def simplify_path(pts: Sequence[Point]) -> tuple[Point, ...]:
    """Collapse consecutive duplicate and collinear waypoints in an orthogonal polyline."""
    out: list[Point] = []
    for pt in pts:
        if out and out[-1] == pt:
            continue
        while len(out) >= 2 and (
            (out[-2][0] == out[-1][0] == pt[0]) or (out[-2][1] == out[-1][1] == pt[1])
        ):
            out.pop()
        out.append(pt)
    return tuple(out)


def ortho_candidates(
    u: Point,
    u_dir: Point,
    v: Point,
    v_dir: Point,
    sheet: tuple[int, int],
) -> list[tuple[Point, ...]]:
    """Generate simplified orthogonal candidate paths from u to v, shortest/simplest first."""
    cands: list[tuple[Point, ...]] = (
        [(u, v)]
        if u[0] == v[0] or u[1] == v[1]
        else [(u, (v[0], u[1]), v), (u, (u[0], v[1]), v)]
    )
    steps = (100, 200, 400, 700)
    step_pairs = sorted(((a, b) for a in steps for b in steps), key=lambda p: (p[0] + p[1], p))
    for us, vs in step_pairs:
        u_out = (u[0] + u_dir[0] * us, u[1] + u_dir[1] * us)
        v_out = (v[0] + v_dir[0] * vs, v[1] + v_dir[1] * vs)
        if not (
            inside_sheet((*u_out, *u_out), sheet)
            and inside_sheet((*v_out, *v_out), sheet)
        ):
            continue
        cands.append((u, u_out, (v_out[0], u_out[1]), v_out, v))
        cands.append((u, u_out, (u_out[0], v_out[1]), v_out, v))
        if us <= 200 and vs <= 200:
            mx = (u_out[0] + v_out[0]) // 200 * 100
            my = (u_out[1] + v_out[1]) // 200 * 100
            cands.append((u, u_out, (mx, u_out[1]), (mx, v_out[1]), v_out, v))
            cands.append((u, u_out, (u_out[0], my), (v_out[0], my), v_out, v))

    seen: set[tuple[Point, ...]] = set()
    unique: list[tuple[Point, ...]] = []
    for raw in cands:
        path = simplify_path(raw)
        if len(path) >= 2 and path not in seen:
            seen.add(path)
            unique.append(path)
    return unique
