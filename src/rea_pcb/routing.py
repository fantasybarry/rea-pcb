"""Route schematic nets using real local wires, power ports, labeled stubs, and no-ERC marks."""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from rea_pcb import geometry as geom
from rea_pcb.geometry import Point, Rect, Segment
from rea_pcb.layout import LayoutConfig, text_box
from rea_pcb.model import Groups, PadKey
from rea_pcb.names import NetName
from rea_pcb.sch_writer import Drawing, Placed, bounds, pin_points

logger = logging.getLogger(__name__)

_H_STUB_LENGTHS = (*range(100, 1100, 100), *range(1200, 2200, 200), 0)
_V_PORT_LENGTHS = (0, 200, 300, 100, 400)
_LBL_STUB_LENGTHS = (200, 100, *range(300, 1100, 100), *range(1200, 1800, 200))


@dataclass
class _Ctx:
    part_box_map: dict[tuple[str, int], Rect]
    all_part_boxes: list[Rect]
    part_text_boxes: list[Rect]
    occupied_texts: list[Rect]
    wires: list[tuple[Point, ...]]
    ports: list[tuple[str, int, int, int]]
    labels: list[tuple[str, int, int, int]]
    committed_segs: list[Segment]
    committed_pts: set[Point]
    cfg: LayoutConfig

    def boxes_except(self, *keys: tuple[str, int]) -> list[Rect]:
        skip = set(keys)
        return [b for k, b in self.part_box_map.items() if k not in skip]

    def add_seg(self, seg: Segment) -> None:
        self.wires.append(seg)
        self.committed_segs.append(seg)
        self.committed_pts.update(seg)

    def text_clear(self, cand: Rect) -> bool:
        return (
            geom.inside_sheet(cand, self.cfg.sheet)
            and not any(geom.boxes_overlap(cand, b) for b in self.occupied_texts)
            and not any(geom.boxes_overlap(cand, pb) for pb in self.all_part_boxes)
        )


def _segment_clear(
    seg: Segment,
    net_pts: frozenset[Point],
    foreign_pts: frozenset[Point],
    part_boxes: Sequence[Rect],
    text_boxes: Sequence[Rect],
    other_segs: Sequence[Segment],
    allow_cross: bool = False,
) -> bool:
    a, b = seg
    if a == b:
        return True
    seg_fn = geom.segs_conflict if allow_cross else geom.segs_touch
    return not (
        any(geom.point_on_seg(fp, a, b) for fp in foreign_pts)
        or any(geom.seg_intersects_box(a, b, tb, frozenset()) for tb in text_boxes)
        or any(geom.seg_intersects_box(a, b, pb, net_pts) for pb in part_boxes)
        or any(seg_fn(seg, other) for other in other_segs)
    )


def _stub_dirs(pt: Point, part: Placed) -> list[tuple[int, int]]:
    bx1, by1, bx2, by2 = bounds(part)
    dx, dy = pt[0] - (bx1 + bx2) / 2.0, pt[1] - (by1 + by2) / 2.0
    if abs(dx) >= abs(dy):
        pri, sec = ((-1, 0) if dx < 0 else (1, 0)), ((0, 1) if dy >= 0 else (0, -1))
    else:
        pri, sec = ((0, -1) if dy < 0 else (0, 1)), ((1, 0) if dx >= 0 else (-1, 0))
    return [pri, sec, (-sec[0], -sec[1]), (-pri[0], -pri[1])]


def _is_vertical_two_sided(p: Placed) -> bool:
    bx1, by1, bx2, by2 = bounds(p)
    pts = pin_points(p).values()
    return any(py >= by2 - 10 or py <= by1 + 10 for _, py in pts) and not any(
        px <= bx1 + 10 or px >= bx2 - 10 for px, _ in pts
    )


def _path_clear(
    path: tuple[Point, ...],
    endpoints: tuple[tuple[Point, Point, tuple[str, int]], tuple[Point, Point, tuple[str, int]]],
    net_pts: frozenset[Point],
    foreign_pts: frozenset[Point],
    other_segs: Sequence[Segment],
    allow_cross: bool,
    ctx: _Ctx,
) -> bool:
    (u, u_dir, u_key), (v, v_dir, v_key) = endpoints
    segs = list(zip(path, path[1:], strict=False))
    for idx, seg in enumerate(segs):
        if not geom.inside_sheet(geom.seg_bounds(seg), ctx.cfg.sheet):
            return False
        ex_u = idx == 0 and geom.exits_outward(u, seg[1], u_dir)
        ex_v = idx == len(segs) - 1 and geom.exits_outward(v, seg[0], v_dir)
        boxes: Sequence[Rect] = (
            ctx.boxes_except(u_key, v_key) if (ex_u and ex_v)
            else ctx.boxes_except(u_key) if ex_u
            else ctx.boxes_except(v_key) if ex_v
            else ctx.all_part_boxes
        )
        if not _segment_clear(
            seg, net_pts, foreign_pts, boxes, ctx.occupied_texts, other_segs, allow_cross
        ):
            return False
    return True


def _route_pair(
    u: Point,
    u_owner: Placed,
    v: Point,
    v_owner: Placed,
    net_pts: frozenset[Point],
    foreign_pts: frozenset[Point],
    other_segs: Sequence[Segment],
    ctx: _Ctx,
) -> tuple[Point, ...] | None:
    """Find a clean orthogonal wire path (direct, L, or pin-exit Z) between u and v."""
    u_dir, v_dir = _stub_dirs(u, u_owner)[0], _stub_dirs(v, v_owner)[0]
    endpoints = ((u, u_dir, (u_owner.ref, u_owner.unit)), (v, v_dir, (v_owner.ref, v_owner.unit)))
    paths = geom.ortho_candidates(u, u_dir, v, v_dir, ctx.cfg.sheet)
    for allow_cross in (False, True):
        for path in paths:
            if _path_clear(path, endpoints, net_pts, foreign_pts, other_segs, allow_cross, ctx):
                return path
    return None


def _route_local_clusters(
    sheet_pins: Sequence[tuple[Point, Placed]],
    foreign_pts: frozenset[Point],
    other_segs: Sequence[Segment],
    ctx: _Ctx,
) -> tuple[list[tuple[Point, ...]], list[Segment], list[list[tuple[Point, Placed]]]]:
    """Wire nearby pins (within cfg.max_wire) into connected clusters using Kruskal MST."""
    unique: list[tuple[Point, Placed]] = []
    seen_pts: set[Point] = set()
    for pt, owner in sorted(sheet_pins, key=lambda x: x[0]):
        if pt not in seen_pts:
            seen_pts.add(pt)
            unique.append((pt, owner))

    n = len(unique)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs = sorted(
        (
            (geom.manhattan(unique[i][0], unique[j][0]), i, j)
            for i in range(n)
            for j in range(i + 1, n)
            if geom.manhattan(unique[i][0], unique[j][0]) <= ctx.cfg.max_wire
        ),
        key=lambda t: t[0],
    )
    net_pt_set = frozenset(pt for pt, _ in unique)
    wires: list[tuple[Point, ...]] = []
    net_segs: list[Segment] = []

    for _, i, j in pairs:
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        path = _route_pair(
            unique[i][0], unique[i][1], unique[j][0], unique[j][1],
            net_pt_set, foreign_pts, other_segs, ctx,
        )
        if path is not None:
            parent[rj] = ri
            wires.append(path)
            net_segs.extend(zip(path, path[1:], strict=False))

    by_root: dict[int, list[tuple[Point, Placed]]] = defaultdict(list)
    for idx, item in enumerate(unique):
        by_root[find(idx)].append(item)
    return wires, net_segs, [by_root[k] for k in sorted(by_root)]


def _collapse_adjacent_pins(
    sheet_pins: Sequence[tuple[Point, Placed]],
    ctx: _Ctx,
) -> list[tuple[Point, Placed]]:
    """Join adjacent 100-mil pins on the same component+net so only one port/label is drawn."""
    by_owner: dict[tuple[str, int], list[tuple[Point, Placed]]] = defaultdict(list)
    for pt, owner in sorted(sheet_pins, key=lambda x: x[0]):
        by_owner[(owner.ref, owner.unit)].append((pt, owner))

    kept: list[tuple[Point, Placed]] = []
    for group in by_owner.values():
        used: set[int] = set()
        for i, (_, owner_i) in enumerate(group):
            if i in used:
                continue
            cluster, used_now = [i], True
            used.add(i)
            while used_now:
                used_now = False
                for j, (pt_j, _) in enumerate(group):
                    if j not in used and any(
                        geom.manhattan(group[k][0], pt_j) == 100 for k in cluster
                    ):
                        cluster.append(j)
                        used.add(j)
                        used_now = True
            pts = [group[k][0] for k in cluster]
            for a, b in zip(pts, pts[1:], strict=False):
                if a[0] == b[0] or a[1] == b[1]:
                    ctx.add_seg((a, b))
            kept.append((pts[0], owner_i))
    return kept


def _place_power_pins(
    nn: NetName,
    sheet_pins: Sequence[tuple[Point, Placed]],
    all_pin_pts: set[Point],
    ctx: _Ctx,
) -> None:
    foreign_pts = frozenset((all_pin_pts | ctx.committed_pts) - {pt for pt, _ in sheet_pins})
    other_segs = list(ctx.committed_segs)
    for pt, owner in _collapse_adjacent_pins(sheet_pins, ctx):
        primary = _stub_dirs(pt, owner)[0]
        orient = 0 if primary[0] > 0 else (1 if primary[1] > 0 else (2 if primary[0] < 0 else 3))
        other_boxes = ctx.boxes_except((owner.ref, owner.unit))
        lengths = _H_STUB_LENGTHS if primary[0] != 0 else _V_PORT_LENGTHS
        chosen: tuple[Point, Segment | None] | None = None
        fallback: tuple[Point, Segment | None] | None = None
        for length in lengths:
            cand = (pt[0] + primary[0] * length, pt[1] + primary[1] * length)
            seg = (pt, cand) if length > 0 else None
            if seg and not _segment_clear(
                seg, frozenset({pt}), foreign_pts, other_boxes, ctx.part_text_boxes, other_segs
            ):
                continue
            fallback = fallback or (cand, seg)
            if ctx.text_clear(geom.port_text_box(cand, nn.name, orient)):
                chosen = (cand, seg)
                break
        port_pt, seg_add = chosen or fallback or (pt, None)
        if seg_add is not None:
            ctx.add_seg(seg_add)
        ctx.committed_pts.add(port_pt)
        ctx.ports.append((nn.name, port_pt[0], port_pt[1], orient))
        ctx.occupied_texts.append(geom.port_text_box(port_pt, nn.name, orient))


def _place_one_label(
    name: str,
    candidates: Sequence[tuple[Point, Placed]],
    foreign_pts: frozenset[Point],
    other_segs: Sequence[Segment],
    ctx: _Ctx,
) -> None:
    """Attach one net label cleanly to a pin (or cluster of wired pins)."""
    def _commit(pt: Point, rot: int, seg: Segment | None) -> None:
        if seg is not None:
            ctx.add_seg(seg)
        ctx.committed_pts.add(pt)
        ctx.labels.append((name, pt[0], pt[1], rot))
        ctx.occupied_texts.append(geom.label_text_box(pt, name, rot))

    fallback: tuple[Point, int, Segment | None] | None = None
    for pt, owner in candidates:
        is_vert = _is_vertical_two_sided(owner)
        other_boxes = ctx.boxes_except((owner.ref, owner.unit))
        if len(candidates) > 1:
            for rot in (0, 2, 4, 6):
                if ctx.text_clear(geom.label_text_box(pt, name, rot)):
                    _commit(pt, rot, None)
                    return
        # Each direction's preferred side is tried at every stub length before the other
        # side: in a column of pins 100 mil apart, one label flipped to the other side of its
        # wire takes its neighbour's space, and the flips chain until a pin has no room.
        for dx, dy in _stub_dirs(pt, owner):
            rot_opts: tuple[int, ...] = (
                ((2, 0) if is_vert else (0, 2)) if dy > 0
                else ((6, 4) if is_vert else (4, 6)) if dy < 0
                else ((2, 6, 0, 4) if (dx < 0 or is_vert) else (0, 4, 2, 6))
            )
            for rot in rot_opts:
                for length in _LBL_STUB_LENGTHS:
                    cand = (pt[0] + dx * length, pt[1] + dy * length)
                    seg = (pt, cand)
                    if not _segment_clear(
                        seg, frozenset({pt}), foreign_pts, other_boxes,
                        ctx.part_text_boxes, other_segs, allow_cross=True,
                    ):
                        continue
                    fallback = fallback or (cand, rot_opts[0], seg)
                    if ctx.text_clear(geom.label_text_box(cand, name, rot)):
                        _commit(cand, rot, seg)
                        return
    pt0, owner0 = candidates[0]
    _commit(*(fallback or (pt0, 2 if _is_vertical_two_sided(owner0) else 0, None)))


def _collect_junctions(net_segs: Sequence[Segment]) -> set[Point]:
    """Return all T-junction and 3+-way intersection points within one net's segments."""
    if not net_segs:
        return set()
    deg: Counter[Point] = Counter(pt for seg in net_segs for pt in seg)
    found = {pt for pt, count in deg.items() if count >= 3}
    for a, b in net_segs:
        found.update(pt for pt in deg if pt != a and pt != b and geom.point_on_seg(pt, a, b))
    return found


def _min_span(item: tuple[NetName, list[tuple[Point, Placed]]]) -> tuple[int, str]:
    pts = [pt for pt, _ in item[1]]
    best = min(
        (geom.manhattan(pts[i], pts[j]) for i in range(len(pts)) for j in range(i + 1, len(pts))),
        default=10**9,
    )
    return (best, item[0].name)


def route(
    parts: Sequence[Placed],
    groups: Groups,
    names: Sequence[NetName],
    cfg: LayoutConfig,
) -> Drawing:
    """Connect placed schematic parts with real local wires, power ports, labels, and no-ERC."""
    _ = groups
    pin_owners: dict[PadKey, list[tuple[Point, Placed]]] = defaultdict(list)
    all_pin_pts: set[Point] = set()
    for part in parts:
        for pin_num, pt in sorted(pin_points(part).items()):
            pin_owners[(part.ref, pin_num)].append((pt, part))
            all_pin_pts.add(pt)

    part_box_map = {(p.ref, p.unit): bounds(p) for p in parts}
    p_texts = [text_box(p, cfg) for p in parts]
    ctx = _Ctx(
        part_box_map=part_box_map, all_part_boxes=list(part_box_map.values()),
        part_text_boxes=p_texts, occupied_texts=list(p_texts),
        wires=[], ports=[], labels=[], committed_segs=[], committed_pts=set(), cfg=cfg,
    )
    unconnected: list[Point] = []
    junctions: set[Point] = set()
    power_nets: list[tuple[NetName, list[tuple[Point, Placed]]]] = []
    signal_nets: list[tuple[NetName, list[tuple[Point, Placed]]]] = []

    for nn in names:
        sheet_pins = [item for key in sorted(nn.group) for item in pin_owners.get(key, ())]
        if not sheet_pins:
            continue
        if len(nn.group) == 1:
            unconnected.extend(pt for pt, _ in sheet_pins)
        elif geom.is_power_name(nn.name):
            power_nets.append((nn, sheet_pins))
        else:
            signal_nets.append((nn, sheet_pins))

    for nn, sheet_pins in power_nets:
        _place_power_pins(nn, sheet_pins, all_pin_pts, ctx)

    for nn, sheet_pins in sorted(signal_nets, key=_min_span):
        present_keys = {key for key in nn.group if key in pin_owners}
        foreign_pts = frozenset((all_pin_pts | ctx.committed_pts) - {pt for pt, _ in sheet_pins})
        other_segs = list(ctx.committed_segs)
        net_wires, net_segs, clusters = _route_local_clusters(
            sheet_pins, foreign_pts, other_segs, ctx
        )
        ctx.wires.extend(net_wires)
        ctx.committed_segs.extend(net_segs)
        for a, b in net_segs:
            ctx.committed_pts.update((a, b))
        net_junctions = _collect_junctions(net_segs)
        junctions.update(net_junctions)
        ctx.committed_pts.update(net_junctions)
        if len(clusters) > 1 or len(present_keys) < len(nn.group):
            for cluster in clusters:
                _place_one_label(nn.name, cluster, foreign_pts, other_segs, ctx)

    logger.debug(
        "Routed %d parts: %d wires, %d ports, %d labels, %d junctions",
        len(parts), len(ctx.wires), len(ctx.ports), len(ctx.labels), len(junctions),
    )
    return Drawing(
        tuple(parts), tuple(ctx.wires), tuple(ctx.ports), tuple(ctx.labels),
        tuple(sorted(set(unconnected))), tuple(sorted(junctions)),
    )
