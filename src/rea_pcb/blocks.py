"""Schematic block grouping: part classification, anchor matching, and template layout."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from rea_pcb import geometry as geom
from rea_pcb.geometry import Rect
from rea_pcb.model import CONNECTOR_PREFIXES, Board, PadKey, Part, natural_key, ref_prefix
from rea_pcb.names import NetName
from rea_pcb.sch_writer import Placed, bounds, pin_points, text_placement
from rea_pcb.symbols import Choice


@dataclass(frozen=True)
class LayoutConfig:
    """Grid, text metrics, routing limits, and sheet dimensions (all in mils)."""

    grid: int = 100
    char_width: int = 60
    cjk_width: int = 110
    text_height: int = 100
    max_wire: int = 3000
    sheet: tuple[int, int] = (15000, 9500)


@dataclass(frozen=True)
class Block:
    """An anchor IC unit together with its locally attached passive components."""

    anchor_ref: str
    unit: int
    symbol_name: str | None
    parts: tuple[Placed, ...]


def snap(v: int, grid: int) -> int:
    """Round value to the nearest grid multiple."""
    return int(round(v / grid)) * grid


def text_box(p: Placed, cfg: LayoutConfig) -> Rect:
    """Return bounding box (x1, y1, x2, y2) covering designator and comment text."""
    (dx, dy), (cx, cy) = text_placement(p)
    dw = geom.text_width_mils(p.ref, cfg.char_width, cfg.cjk_width)
    if not p.comment:
        return (dx, dy, dx + dw, dy + cfg.text_height)
    cw = geom.text_width_mils(p.comment, cfg.char_width, cfg.cjk_width)
    return (min(dx, cx), min(dy, cy), max(dx + dw, cx + cw), max(dy, cy) + cfg.text_height)


def full_box(p: Placed, cfg: LayoutConfig) -> Rect:
    """Return combined bounding box of symbol body, pins, and text."""
    return geom.merge_boxes((bounds(p), text_box(p, cfg)))


def alley_box(p: Placed, pad_to_net: Mapping[PadKey, str], cfg: LayoutConfig) -> Rect:
    """Return full bounding box expanded by required pin-label/power-port alleys."""
    return geom.pin_alley_box(bounds(p), full_box(p, cfg), pin_points(p), p.ref, pad_to_net)


def make_placed(p: Part, unit: int, ch: Choice | None, x: int = 0, y: int = 0) -> Placed:
    """Construct a Placed unit at (x, y) from a PCB Part and its symbol Choice."""
    return Placed(p.ref, unit, ch.symbol if ch else None, p.pads, p.comment, x, y, 0)


def _is_connector(part: Part, choice: Choice | None) -> bool:
    return ref_prefix(part.ref) in CONNECTOR_PREFIXES or (
        choice is not None and choice.symbol is not None and choice.symbol.name.startswith("CN_")
    )


def _find_free_spot(
    proto: Placed,
    target_x: int,
    target_y: int,
    side: int,
    occupied: Sequence[Rect],
    pad_to_net: Mapping[PadKey, str],
    cfg: LayoutConfig,
    margin: int = 20,
) -> Placed:
    tx, ty = snap(target_x, cfg.grid), snap(target_y, cfg.grid)
    dy_steps = (0, -600, 600, -700, 700, -800, 800, -900, 900, -1000, 1000, -1200, 1200)
    for col in range(60):
        cx = tx + side * col * 200
        for dy in dy_steps:
            cand = replace(proto, x=cx, y=ty + dy)
            if not any(
                geom.boxes_overlap(alley_box(cand, pad_to_net, cfg), o, margin) for o in occupied
            ):
                return cand
    return replace(proto, x=tx, y=ty)


def _classify_parts(
    board: Board,
    choices: Mapping[str, Choice],
    pad_to_net: Mapping[PadKey, str],
) -> tuple[list[Part], dict[str, list[Part]], list[tuple[Part, Placed]], list[Part]]:
    connectors: list[Part] = []
    decaps: dict[str, list[Part]] = defaultdict(list)
    anchors: list[tuple[Part, Placed]] = []
    small_parts: list[Part] = []

    for part in sorted(board.parts, key=lambda p: natural_key(p.ref)):
        ch = choices.get(part.ref)
        if _is_connector(part, ch):
            connectors.append(part)
        elif len(part.pads) >= 3:
            units = ch.symbol.units if (ch and ch.symbol) else 1
            anchors.extend((part, make_placed(part, u, ch)) for u in range(1, units + 1))
        elif len(part.pads) == 2:
            n0 = pad_to_net.get((part.ref, part.pads[0]), "")
            n1 = pad_to_net.get((part.ref, part.pads[1]), "")
            if n0 and n1 and geom.is_power_name(n0) and geom.is_power_name(n1):
                rail = (
                    n0 if not geom.is_gnd_name(n0)
                    else (n1 if not geom.is_gnd_name(n1) else "GND")
                )
                decaps[rail].append(part)
            else:
                small_parts.append(part)
        else:
            small_parts.append(part)
    return connectors, decaps, anchors, small_parts


def _assign_small_parts(
    small_parts: Sequence[Part],
    anchors: Sequence[tuple[Part, Placed]],
    pad_to_net: Mapping[PadKey, str],
) -> tuple[dict[int, list[tuple[str, Part]]], list[Part]]:
    anchor_nets: list[dict[str, str]] = []
    for part, proto in anchors:
        net_to_pin: dict[str, str] = {}
        for pin_num in sorted(pin_points(proto), key=natural_key):
            net = pad_to_net.get((part.ref, pin_num), "")
            if net and not geom.is_power_name(net):
                net_to_pin.setdefault(net, pin_num)
        anchor_nets.append(net_to_pin)

    assigned: dict[int, list[tuple[str, Part]]] = defaultdict(list)
    orphans: list[Part] = []
    for part in small_parts:
        part_nets = {
            net
            for pad in part.pads
            if (net := pad_to_net.get((part.ref, pad), "")) and not geom.is_power_name(net)
        }
        if not anchors:
            orphans.append(part)
            continue
        best_idx, best_pin = 0, ""
        best_score: tuple[int, float, tuple[tuple[int, int | str], ...], int] = (-1, -1e18, (), 0)
        for idx, (ap, ap_proto) in enumerate(anchors):
            shared = sorted(part_nets & set(anchor_nets[idx]))
            dist = math.hypot(part.x - ap.x, part.y - ap.y)
            score = (len(shared), -dist, natural_key(ap.ref), -ap_proto.unit)
            if score > best_score:
                best_score, best_idx = score, idx
                best_pin = anchor_nets[idx][shared[0]] if shared else ""
        assigned[best_idx].append((best_pin, part))
    return assigned, orphans


def _layout_anchor_block(
    ap: Part,
    ap_proto: Placed,
    children: Sequence[tuple[str, Part]],
    choices: Mapping[str, Choice],
    pad_to_net: Mapping[PadKey, str],
    templates: dict[str, dict[tuple[str, str, int], tuple[int, int]]],
    cfg: LayoutConfig,
) -> Block:
    sym_name = ap_proto.symbol.name if ap_proto.symbol is not None else None
    abx1, aby1, abx2, aby2 = full_box(ap_proto, cfg)
    anchor_cx, anchor_cy = (abx1 + abx2) // 2, (aby1 + aby2) // 2
    ap_pins = pin_points(ap_proto)

    by_group: dict[tuple[str, str], list[Part]] = defaultdict(list)
    for pin_num, cp in children:
        by_group[(pin_num, ref_prefix(cp.ref))].append(cp)
    keyed = [
        ((pin_num, pref, rank), cp)
        for (pin_num, pref), plist in sorted(by_group.items())
        for rank, cp in enumerate(sorted(plist, key=lambda p: natural_key(p.ref)))
    ]

    occupied: list[Rect] = [alley_box(ap_proto, pad_to_net, cfg)]
    placed_in_block: list[Placed] = [ap_proto]
    tmpl = templates.get(sym_name) if sym_name is not None else None
    extras: list[tuple[tuple[str, str, int], Part]] = []

    if tmpl is not None:
        for ckey, cp in keyed:
            if ckey in tmpl:
                c_placed = make_placed(cp, 1, choices.get(cp.ref), *tmpl[ckey])
                placed_in_block.append(c_placed)
                occupied.append(alley_box(c_placed, pad_to_net, cfg))
            else:
                extras.append((ckey, cp))
    else:
        extras = keyed

    recorded: dict[tuple[str, str, int], tuple[int, int]] = {}
    for ckey, cp in extras:
        pin_num, proto = ckey[0], make_placed(cp, 1, choices.get(cp.ref))
        if pin_num and pin_num in ap_pins:
            px, py = ap_pins[pin_num]
            side = -1 if px < anchor_cx else 1
            target_x, target_y = ((abx1 - 300) if side < 0 else (abx2 + 200)), py
        else:
            side, target_x, target_y = 1, abx2 + 200, anchor_cy
        placed_child = _find_free_spot(proto, target_x, target_y, side, occupied, pad_to_net, cfg)
        placed_in_block.append(placed_child)
        occupied.append(alley_box(placed_child, pad_to_net, cfg))
        recorded[ckey] = (placed_child.x, placed_child.y)

    if sym_name is not None and sym_name not in templates:
        templates[sym_name] = recorded
    return Block(ap.ref, ap_proto.unit, sym_name, tuple(placed_in_block))


def build_blocks(
    board: Board,
    choices: Mapping[str, Choice],
    names: Sequence[NetName],
    cfg: LayoutConfig,
) -> tuple[list[Part], dict[str, list[Part]], list[Block], dict[PadKey, str]]:
    """Group board parts into edge connectors, decoupling caps, and local anchor blocks."""
    pad_to_net: dict[PadKey, str] = {
        pad: nn.name for nn in names if len(nn.group) > 1 for pad in nn.group
    }
    connectors, decaps, anchors, small_parts = _classify_parts(board, choices, pad_to_net)
    assigned, orphans = _assign_small_parts(small_parts, anchors, pad_to_net)

    templates: dict[str, dict[tuple[str, str, int], tuple[int, int]]] = {}
    blocks = [
        _layout_anchor_block(
            ap, ap_proto, assigned.get(idx, ()), choices, pad_to_net, templates, cfg
        )
        for idx, (ap, ap_proto) in enumerate(anchors)
    ]
    blocks.extend(
        Block(op.ref, 1, None, (make_placed(op, 1, choices.get(op.ref)),)) for op in orphans
    )
    return connectors, decaps, blocks, pad_to_net
