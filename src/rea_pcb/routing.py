"""Route schematic nets using power ports, obstacle-free wires, or labeled stubs."""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from collections.abc import Sequence

from rea_pcb import geometry as geom
from rea_pcb.geometry import Rect
from rea_pcb.layout import LayoutConfig, text_box
from rea_pcb.model import Groups, PadKey
from rea_pcb.names import NetName
from rea_pcb.sch_writer import Drawing, Placed, bounds, pin_points

logger = logging.getLogger(__name__)

_Point = tuple[int, int]
_Segment = tuple[_Point, _Point]
_H_STUB_LENGTHS = (
    100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1200, 1400, 1600, 1800, 2000, 0
)
_V_PORT_LENGTHS = (0, 200, 300, 100, 400)
_LBL_STUB_LENGTHS = (200, 100, 300, 400, 500, 600, 700, 800, 900, 1000, 1200, 1400, 1600)


def _seg_intersects_box(a: _Point, b: _Point, rect: Rect, allowed: frozenset[_Point]) -> bool:
    """Return True if orthogonal segment (a, b) touches or enters rect (ignoring allowed pins)."""
    x1, y1, x2, y2 = rect
    ax, ay = a
    bx, by = b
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


def _point_on_seg(pt: _Point, a: _Point, b: _Point) -> bool:
    px, py = pt
    x1, y1 = a
    x2, y2 = b
    if px < min(x1, x2) or px > max(x1, x2) or py < min(y1, y2) or py > max(y1, y2):
        return False
    return (x2 - x1) * (py - y1) == (y2 - y1) * (px - x1)


def _segs_touch(s1: _Segment, s2: _Segment) -> bool:
    (ax1, ay1), (ax2, ay2) = s1
    (bx1, by1), (bx2, by2) = s2
    return not (
        max(ax1, ax2) < min(bx1, bx2)
        or max(bx1, bx2) < min(ax1, ax2)
        or max(ay1, ay2) < min(by1, by2)
        or max(by1, by2) < min(ay1, ay2)
    )


def _segment_clear(
    seg: _Segment,
    net_pts: frozenset[_Point],
    foreign_pins: frozenset[_Point],
    part_boxes: Sequence[Rect],
    text_boxes: Sequence[Rect],
    existing_segs: Sequence[_Segment],
) -> bool:
    a, b = seg
    if a == b:
        return True
    return not (
        any(_point_on_seg(fp, a, b) for fp in foreign_pins)
        or any(_seg_intersects_box(a, b, tb, frozenset()) for tb in text_boxes)
        or any(_seg_intersects_box(a, b, pb, net_pts) for pb in part_boxes)
        or any(_segs_touch(seg, other) for other in existing_segs)
    )


def _manhattan(a: _Point, b: _Point) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _candidate_paths(a: _Point, b: _Point) -> list[tuple[_Point, ...]]:
    if a == b:
        return []
    if a[0] == b[0] or a[1] == b[1]:
        return [(a, b)]
    return [(a, (b[0], a[1]), b), (a, (a[0], b[1]), b)]


def _try_wire_net(
    pts: Sequence[_Point],
    foreign_pins: frozenset[_Point],
    part_boxes: Sequence[Rect],
    text_boxes: Sequence[Rect],
    existing_segs: Sequence[_Segment],
    max_wire: int,
) -> tuple[list[tuple[_Point, ...]], list[_Segment]] | None:
    unique_pts = sorted(set(pts))
    if len(unique_pts) < 2:
        return [], []
    for i in range(len(unique_pts)):
        for j in range(i + 1, len(unique_pts)):
            if _manhattan(unique_pts[i], unique_pts[j]) > max_wire:
                return None

    connected, remaining = {unique_pts[0]}, set(unique_pts[1:])
    edges: list[tuple[_Point, _Point]] = []
    while remaining:
        _, u, v = min((_manhattan(a, b), a, b) for a in connected for b in remaining)
        edges.append((u, v))
        connected.add(v)
        remaining.remove(v)

    net_pt_set = frozenset(unique_pts)
    wires: list[tuple[_Point, ...]] = []
    segs: list[_Segment] = []
    for u, v in edges:
        chosen = next(
            (
                cand
                for cand in _candidate_paths(u, v)
                if all(
                    _segment_clear(
                        s, net_pt_set, foreign_pins, part_boxes, text_boxes, existing_segs
                    )
                    for s in zip(cand, cand[1:], strict=False)
                )
            ),
            None,
        )
        if chosen is None:
            return None
        wires.append(chosen)
        segs.extend(zip(chosen, chosen[1:], strict=False))
    return wires, segs


def _pin_dir_to_orient(dx: int, dy: int) -> int:
    return 0 if dx > 0 else (1 if dy > 0 else (2 if dx < 0 else 3))


def _text_clear(
    cand: Rect,
    part_boxes: Sequence[Rect],
    occupied: Sequence[Rect],
    sheet: tuple[int, int],
) -> bool:
    if not geom.inside_sheet(cand, sheet):
        return False
    return not any(geom.boxes_overlap(cand, b) for b in occupied) and not any(
        geom.boxes_overlap(cand, pb) for pb in part_boxes
    )


def _is_vertical_two_sided(p: Placed) -> bool:
    bx1, by1, bx2, by2 = bounds(p)
    pts = pin_points(p).values()
    return any(py >= by2 - 10 or py <= by1 + 10 for _, py in pts) and not any(
        px <= bx1 + 10 or px >= bx2 - 10 for px, _ in pts
    )


def _stub_dirs(pt: _Point, part: Placed) -> list[tuple[int, int]]:
    bx1, by1, bx2, by2 = bounds(part)
    dx, dy = pt[0] - (bx1 + bx2) / 2.0, pt[1] - (by1 + by2) / 2.0
    if abs(dx) >= abs(dy):
        pri = (-1, 0) if dx < 0 else (1, 0)
        sec = (0, 1) if dy >= 0 else (0, -1)
    else:
        pri = (0, -1) if dy < 0 else (0, 1)
        sec = (1, 0) if dx >= 0 else (-1, 0)
    return [pri, sec, (-sec[0], -sec[1]), (-pri[0], -pri[1])]


def _collapse_adjacent_pins(
    sheet_pins: Sequence[tuple[_Point, Placed]],
    wires: list[tuple[_Point, ...]],
    committed_segs: list[_Segment],
) -> list[tuple[_Point, Placed]]:
    """Join adjacent 100-mil pins on the same component+net so only one port/label is drawn."""
    by_owner: dict[tuple[str, int], list[tuple[_Point, Placed]]] = defaultdict(list)
    for pt, owner in sorted(sheet_pins, key=lambda x: x[0]):
        by_owner[(owner.ref, owner.unit)].append((pt, owner))

    kept: list[tuple[_Point, Placed]] = []
    for group in by_owner.values():
        used: set[int] = set()
        for i, (_, owner_i) in enumerate(group):
            if i in used:
                continue
            cluster = [i]
            used.add(i)
            changed = True
            while changed:
                changed = False
                for j, (pt_j, _) in enumerate(group):
                    if j not in used and any(
                        _manhattan(group[k][0], pt_j) == 100 for k in cluster
                    ):
                        cluster.append(j)
                        used.add(j)
                        changed = True
            pts = [group[k][0] for k in cluster]
            for a, b in zip(pts, pts[1:], strict=False):
                if a[0] == b[0] or a[1] == b[1]:
                    wires.append((a, b))
                    committed_segs.append((a, b))
            kept.append((pts[0], owner_i))
    return kept


def _place_power_pins(
    nn: NetName,
    sheet_pins: Sequence[tuple[_Point, Placed]],
    all_pin_pts: set[_Point],
    part_box_map: dict[tuple[str, int], Rect],
    all_part_boxes: Sequence[Rect],
    t_boxes: Sequence[Rect],
    occupied_texts: list[Rect],
    wires: list[tuple[_Point, ...]],
    ports: list[tuple[str, int, int, int]],
    committed_segs: list[_Segment],
    cfg: LayoutConfig,
) -> None:
    foreign = frozenset(all_pin_pts - {pt for pt, _ in sheet_pins})
    # Stubs may touch this net's own wires; only other nets' wires block them.
    other_net_segs = list(committed_segs)
    for pt, owner in _collapse_adjacent_pins(sheet_pins, wires, committed_segs):
        primary = _stub_dirs(pt, owner)[0]
        orient = _pin_dir_to_orient(*primary)
        other_boxes = [b for k, b in part_box_map.items() if k != (owner.ref, owner.unit)]
        lengths = _H_STUB_LENGTHS if primary[0] != 0 else _V_PORT_LENGTHS
        chosen: tuple[_Point, _Segment | None] | None = None
        fallback: tuple[_Point, _Segment | None] | None = None
        for length in lengths:
            cand = (pt[0] + primary[0] * length, pt[1] + primary[1] * length)
            seg = (pt, cand) if length > 0 else None
            if seg and not _segment_clear(
                seg, frozenset({pt}), foreign, other_boxes, t_boxes, other_net_segs
            ):
                continue
            if fallback is None:
                fallback = (cand, seg)
            pbox = geom.port_text_box(cand, nn.name, orient)
            if _text_clear(pbox, all_part_boxes, occupied_texts, cfg.sheet):
                chosen = (cand, seg)
                break
        port_pt, seg_add = chosen or fallback or (pt, None)
        if seg_add is not None:
            wires.append(seg_add)
            committed_segs.append(seg_add)
        ports.append((nn.name, port_pt[0], port_pt[1], orient))
        occupied_texts.append(geom.port_text_box(port_pt, nn.name, orient))


def _place_label_pins(
    nn: NetName,
    sheet_pins: Sequence[tuple[_Point, Placed]],
    foreign: frozenset[_Point],
    part_box_map: dict[tuple[str, int], Rect],
    all_part_boxes: Sequence[Rect],
    t_boxes: Sequence[Rect],
    occupied_texts: list[Rect],
    wires: list[tuple[_Point, ...]],
    labels: list[tuple[str, int, int, int]],
    committed_segs: list[_Segment],
    cfg: LayoutConfig,
) -> None:
    # Stubs may touch this net's own wires; only other nets' wires block them.
    other_net_segs = list(committed_segs)
    for pt, owner in _collapse_adjacent_pins(sheet_pins, wires, committed_segs):
        is_vert = _is_vertical_two_sided(owner)
        other_boxes = [b for k, b in part_box_map.items() if k != (owner.ref, owner.unit)]
        chosen: tuple[_Point, int, _Segment | None] | None = None
        fallback: tuple[_Point, int, _Segment | None] | None = None
        for length in _LBL_STUB_LENGTHS:
            for dx, dy in _stub_dirs(pt, owner):
                cand = (pt[0] + dx * length, pt[1] + dy * length)
                seg = (pt, cand)
                if not _segment_clear(
                    seg, frozenset({pt}), foreign, other_boxes, t_boxes, other_net_segs
                ):
                    continue
                rot_opts: tuple[int, ...]
                if dy > 0:
                    rot_opts = (2, 0) if is_vert else (0, 2)
                elif dy < 0:
                    rot_opts = (6, 4) if is_vert else (4, 6)
                else:
                    rot_opts = (2, 6, 0, 4) if (dx < 0 or is_vert) else (0, 4, 2, 6)
                if fallback is None:
                    fallback = (cand, rot_opts[0], seg)
                for rot in rot_opts:
                    if _text_clear(
                        geom.label_text_box(cand, nn.name, rot),
                        all_part_boxes,
                        occupied_texts,
                        cfg.sheet,
                    ):
                        chosen = (cand, rot, seg)
                        break
                if chosen is not None:
                    break
            if chosen is not None:
                break
        lbl_pt, lbl_rot, lbl_seg = chosen or fallback or (pt, 2 if is_vert else 0, None)
        if lbl_seg is not None:
            wires.append(lbl_seg)
            committed_segs.append(lbl_seg)
        labels.append((nn.name, lbl_pt[0], lbl_pt[1], lbl_rot))
        occupied_texts.append(geom.label_text_box(lbl_pt, nn.name, lbl_rot))


def route(
    parts: Sequence[Placed],
    groups: Groups,
    names: Sequence[NetName],
    cfg: LayoutConfig,
) -> Drawing:
    """Connect placed schematic parts with power ports, wires, labels, and no-ERC marks."""
    _ = groups
    pin_owners: dict[PadKey, list[tuple[_Point, Placed]]] = defaultdict(list)
    all_pin_pts: set[_Point] = set()
    for part in parts:
        for pin_num, pt in sorted(pin_points(part).items()):
            pin_owners[(part.ref, pin_num)].append((pt, part))
            all_pin_pts.add(pt)

    part_box_map = {(p.ref, p.unit): bounds(p) for p in parts}
    all_part_boxes = list(part_box_map.values())
    t_boxes = [text_box(p, cfg) for p in parts]
    occupied_texts: list[Rect] = list(t_boxes)

    wires: list[tuple[_Point, ...]] = []
    ports: list[tuple[str, int, int, int]] = []
    labels: list[tuple[str, int, int, int]] = []
    unconnected: list[_Point] = []
    junctions: set[_Point] = set()
    committed_segs: list[_Segment] = []

    for nn in names:
        sheet_pins = [item for key in sorted(nn.group) for item in pin_owners.get(key, ())]
        if not sheet_pins:
            continue
        if len(nn.group) == 1:
            unconnected.extend(pt for pt, _ in sheet_pins)
            continue
        if geom.is_power_name(nn.name):
            _place_power_pins(
                nn, sheet_pins, all_pin_pts, part_box_map, all_part_boxes,
                t_boxes, occupied_texts, wires, ports, committed_segs, cfg,
            )
            continue

        present_keys = {key for key in nn.group if key in pin_owners}
        net_pts = [pt for pt, _ in sheet_pins]
        foreign = frozenset(all_pin_pts - set(net_pts))
        routed = (
            _try_wire_net(net_pts, foreign, all_part_boxes, t_boxes, committed_segs, cfg.max_wire)
            if len(present_keys) == len(nn.group)
            else None
        )
        if routed is not None:
            net_wires, net_segs = routed
            wires.extend(net_wires)
            committed_segs.extend(net_segs)
            deg: Counter[_Point] = Counter(pt for seg in net_segs for pt in seg)
            junctions.update(pt for pt, c in deg.items() if c >= 3)
            for a, b in net_segs:
                junctions.update(
                    pt for pt in deg if pt != a and pt != b and _point_on_seg(pt, a, b)
                )
        else:
            _place_label_pins(
                nn, sheet_pins, foreign, part_box_map, all_part_boxes,
                t_boxes, occupied_texts, wires, labels, committed_segs, cfg,
            )

    logger.debug(
        "Routed %d parts: %d wires, %d ports, %d labels",
        len(parts), len(wires), len(ports), len(labels),
    )
    return Drawing(
        tuple(parts), tuple(wires), tuple(ports), tuple(labels),
        tuple(sorted(set(unconnected))), tuple(sorted(junctions)),
    )
