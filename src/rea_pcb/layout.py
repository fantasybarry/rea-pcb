"""Schematic block grouping, pin-alley spacing, grid placement, and multi-sheet partitioning."""

from __future__ import annotations

import logging
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from rea_pcb import geometry as geom
from rea_pcb.geometry import Rect
from rea_pcb.model import Board, Groups, PadKey, Part
from rea_pcb.names import NetName
from rea_pcb.sch_writer import Placed, bounds, pin_points, text_placement
from rea_pcb.symbols import Choice

logger = logging.getLogger(__name__)

_PREFIX_RE = re.compile(r"^[A-Za-z]+")
_NATURAL_RE = re.compile(r"(\d+)")
_CONNECTOR_PREFIXES = frozenset({"J", "CN", "P", "NC"})
MAX_PARTS_PER_SHEET = 100


@dataclass(frozen=True)
class LayoutConfig:
    """Grid, text metrics, routing limits, and sheet dimensions (all in mils)."""

    grid: int = 100
    char_width: int = 60
    cjk_width: int = 110
    text_height: int = 100
    max_wire: int = 3000
    sheet: tuple[int, int] = (15000, 9500)


def _snap(v: int, g: int) -> int:
    return int(round(v / g)) * g


def _snap_up(v: int, g: int) -> int:
    return int(math.ceil(v / g)) * g


def _snap_down(v: int, g: int) -> int:
    return int(math.floor(v / g)) * g


def _natural_key(text: str) -> tuple[tuple[int, int | str], ...]:
    return tuple(
        (0, int(c)) if c.isdigit() else (1, c.upper()) for c in _NATURAL_RE.split(text) if c
    )


def _ref_prefix(ref: str) -> str:
    m = _PREFIX_RE.match(ref.strip())
    return m.group(0).upper() if m else ""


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


def _alley(p: Placed, pad_to_net: Mapping[PadKey, str], cfg: LayoutConfig) -> Rect:
    return geom.pin_alley_box(bounds(p), full_box(p, cfg), pin_points(p), p.ref, pad_to_net)


def _is_connector(part: Part, choice: Choice | None) -> bool:
    return _ref_prefix(part.ref) in _CONNECTOR_PREFIXES or (
        choice is not None and choice.symbol is not None and choice.symbol.name.startswith("CN_")
    )


def _make_placed(p: Part, unit: int, ch: Choice | None, x: int = 0, y: int = 0) -> Placed:
    return Placed(p.ref, unit, ch.symbol if ch else None, p.pads, p.comment, x, y, 0)


def _block_box(
    items: Sequence[Placed], cfg: LayoutConfig, p2n: Mapping[PadKey, str] | None = None
) -> Rect:
    return geom.merge_boxes(
        [full_box(p, cfg) if p2n is None else _alley(p, p2n, cfg) for p in items]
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
    tx, ty = _snap(target_x, cfg.grid), _snap(target_y, cfg.grid)
    dy_steps = (0, -600, 600, -700, 700, -800, 800, -900, 900, -1000, 1000, -1200, 1200)
    for col in range(0, 60):
        cx = tx + side * col * 200
        for dy in dy_steps:
            cand = replace(proto, x=cx, y=ty + dy)
            if not any(
                geom.boxes_overlap(_alley(cand, pad_to_net, cfg), o, margin) for o in occupied
            ):
                return cand
    return replace(proto, x=tx, y=ty)


@dataclass(frozen=True)
class _Block:
    anchor_ref: str
    unit: int
    symbol_name: str | None
    parts: tuple[Placed, ...]


def _build_blocks(
    board: Board,
    choices: Mapping[str, Choice],
    names: Sequence[NetName],
    cfg: LayoutConfig,
) -> tuple[list[Part], dict[str, list[Part]], list[_Block], dict[PadKey, str]]:
    pad_to_net: dict[PadKey, str] = {
        pad: nn.name for nn in names if len(nn.group) > 1 for pad in nn.group
    }
    connectors: list[Part] = []
    decaps: dict[str, list[Part]] = defaultdict(list)
    anchor_protos: list[tuple[Part, Placed]] = []
    small_parts: list[Part] = []

    for part in sorted(board.parts, key=lambda p: _natural_key(p.ref)):
        ch = choices.get(part.ref)
        if _is_connector(part, ch):
            connectors.append(part)
        elif len(part.pads) >= 3:
            units = ch.symbol.units if (ch and ch.symbol) else 1
            anchor_protos.extend((part, _make_placed(part, u, ch)) for u in range(1, units + 1))
        elif len(part.pads) == 2:
            n0, n1 = pad_to_net.get((part.ref, part.pads[0]), ""), pad_to_net.get(
                (part.ref, part.pads[1]), ""
            )
            if n0 and n1 and geom.is_power_name(n0) and geom.is_power_name(n1):
                rail = (
                    n0 if not geom.is_gnd_name(n0) else (n1 if not geom.is_gnd_name(n1) else "GND")
                )
                decaps[rail].append(part)
            else:
                small_parts.append(part)
        else:
            small_parts.append(part)

    anchor_nets: list[dict[str, str]] = []
    for part, proto in anchor_protos:
        net_to_pin: dict[str, str] = {}
        for pin_num in sorted(pin_points(proto), key=_natural_key):
            net = pad_to_net.get((part.ref, pin_num), "")
            if net and not geom.is_power_name(net):
                net_to_pin.setdefault(net, pin_num)
        anchor_nets.append(net_to_pin)

    assigned: dict[int, list[tuple[str, Part]]] = defaultdict(list)
    orphans: list[Part] = []
    for part in small_parts:
        part_nets = {
            pad_to_net.get((part.ref, pad), "")
            for pad in part.pads
            if pad_to_net.get((part.ref, pad), "")
            and not geom.is_power_name(pad_to_net.get((part.ref, pad), ""))
        }
        if not anchor_protos:
            orphans.append(part)
            continue
        best_idx, best_pin = 0, ""
        best_score: tuple[int, float, tuple[tuple[int, int | str], ...], int] = (-1, -1e18, (), 0)
        for idx, (ap, ap_proto) in enumerate(anchor_protos):
            shared = sorted(part_nets & set(anchor_nets[idx]))
            dist = math.hypot(part.x - ap.x, part.y - ap.y)
            score = (len(shared), -dist, _natural_key(ap.ref), -ap_proto.unit)
            if score > best_score:
                best_score, best_idx = score, idx
                best_pin = anchor_nets[idx][shared[0]] if shared else ""
        assigned[best_idx].append((best_pin, part))

    templates: dict[str, dict[tuple[str, str, int], tuple[int, int]]] = {}
    blocks: list[_Block] = []
    for idx, (ap, ap_proto) in enumerate(anchor_protos):
        sym_name = ap_proto.symbol.name if ap_proto.symbol is not None else None
        abx1, aby1, abx2, aby2 = full_box(ap_proto, cfg)
        anchor_cx, anchor_cy = (abx1 + abx2) // 2, (aby1 + aby2) // 2
        ap_pins = pin_points(ap_proto)

        by_group: dict[tuple[str, str], list[Part]] = defaultdict(list)
        for pin_num, cp in assigned.get(idx, []):
            by_group[(pin_num, _ref_prefix(cp.ref))].append(cp)
        keyed = [
            ((pin_num, pref, rank), cp)
            for (pin_num, pref), plist in sorted(by_group.items())
            for rank, cp in enumerate(sorted(plist, key=lambda p: _natural_key(p.ref)))
        ]
        occupied: list[Rect] = [_alley(ap_proto, pad_to_net, cfg)]
        placed_in_block: list[Placed] = [ap_proto]
        tmpl = templates.get(sym_name) if sym_name is not None else None
        extras: list[tuple[tuple[str, str, int], Part]] = []

        if tmpl is not None:
            for ckey, cp in keyed:
                if ckey in tmpl:
                    c_placed = _make_placed(cp, 1, choices.get(cp.ref), *tmpl[ckey])
                    placed_in_block.append(c_placed)
                    occupied.append(_alley(c_placed, pad_to_net, cfg))
                else:
                    extras.append((ckey, cp))
        else:
            extras = keyed

        recorded: dict[tuple[str, str, int], tuple[int, int]] = {}
        for ckey, cp in extras:
            pin_num, proto = ckey[0], _make_placed(cp, 1, choices.get(cp.ref))
            if pin_num and pin_num in ap_pins:
                px, py = ap_pins[pin_num]
                side = -1 if px < anchor_cx else 1
                target_x, target_y = ((abx1 - 300) if side < 0 else (abx2 + 200)), py
            else:
                side, target_x, target_y = 1, abx2 + 200, anchor_cy
            placed_child = _find_free_spot(
                proto, target_x, target_y, side, occupied, pad_to_net, cfg
            )
            placed_in_block.append(placed_child)
            occupied.append(_alley(placed_child, pad_to_net, cfg))
            recorded[ckey] = (placed_child.x, placed_child.y)

        if sym_name is not None and sym_name not in templates:
            templates[sym_name] = recorded
        blocks.append(_Block(ap.ref, ap_proto.unit, sym_name, tuple(placed_in_block)))

    blocks.extend(
        _Block(op.ref, 1, None, (_make_placed(op, 1, choices.get(op.ref)),)) for op in orphans
    )
    return connectors, decaps, blocks, pad_to_net


def _shift_block(items: Sequence[Placed], dx: int, dy: int) -> tuple[Placed, ...]:
    return tuple(replace(p, x=p.x + dx, y=p.y + dy) for p in items)


def _pack_sheet(
    connectors: Sequence[Part],
    decaps: Mapping[str, Sequence[Part]],
    blocks: Sequence[_Block],
    choices: Mapping[str, Choice],
    moves: Mapping[str, tuple[int, int]],
    pad_to_net: Mapping[PadKey, str],
    cfg: LayoutConfig,
) -> tuple[Placed, ...]:
    sheet_w, sheet_h = cfg.sheet
    grid = cfg.grid
    placed_all: list[Placed] = []
    conns_sorted = sorted(connectors, key=lambda p: (p.x, _natural_key(p.ref)))
    left_count = (len(conns_sorted) + 1) // 2 if len(conns_sorted) > 1 else len(conns_sorted)
    left_edge_max_x, right_edge_min_x = 400, sheet_w - 400
    left_conn_min_y, right_conn_min_y = sheet_h, sheet_h

    for side_idx, group in enumerate((conns_sorted[:left_count], conns_sorted[left_count:])):
        cursor_y = _snap_down(sheet_h - 400, grid)
        for cp in group:
            proto = _make_placed(cp, 1, choices.get(cp.ref))
            ax1, _, ax2, ay2 = _alley(proto, pad_to_net, cfg)
            x = _snap_up(300 - ax1, grid) if not side_idx else _snap_down(sheet_w - 300 - ax2, grid)
            p = replace(proto, x=x, y=_snap_down(cursor_y - ay2, grid))
            placed_all.append(p)
            ab = _alley(p, pad_to_net, cfg)
            if not side_idx:
                left_edge_max_x = max(left_edge_max_x, ab[2])
                left_conn_min_y = min(left_conn_min_y, ab[1])
            else:
                right_edge_min_x = min(right_edge_min_x, ab[0])
                right_conn_min_y = min(right_conn_min_y, ab[1])
            cursor_y = ab[1] - 200

    center_left = _snap_up(left_edge_max_x + 100, grid)
    center_right = _snap_down(right_edge_min_x - 100, grid)

    decap_bottom_y = _snap_down(sheet_h - 300, grid)
    if decaps:
        max_ay2 = max(
            _alley(_make_placed(d, 1, choices.get(d.ref)), pad_to_net, cfg)[3]
            for pl in decaps.values() for d in pl
        )
        row_y = _snap_down(sheet_h - 200 - max_ay2, grid)
        cur_x, min_y_seen = center_left, row_y
        for rail in sorted(decaps, key=lambda r: (-len(decaps[r]), r)):
            for dp in sorted(decaps[rail], key=lambda p: _natural_key(p.ref)):
                proto = _make_placed(dp, 1, choices.get(dp.ref))
                ax1, _, ax2, ay2 = _alley(proto, pad_to_net, cfg)
                if cur_x + (ax2 - ax1) > center_right and cur_x > center_left:
                    cur_x, row_y = center_left, _snap_down(min_y_seen - 100 - ay2, grid)
                p = replace(proto, x=_snap_up(cur_x - ax1, grid), y=_snap(row_y, grid))
                placed_all.append(p)
                ab = _alley(p, pad_to_net, cfg)
                cur_x, min_y_seen = _snap_up(ab[2] + 100, grid), min(min_y_seen, ab[1])
            cur_x += 100
        decap_bottom_y = _snap_down(min_y_seen - 100, grid)

    shelf_top = decap_bottom_y
    row_left = center_left if shelf_top >= left_conn_min_y - 100 else 200
    row_right = center_right if shelf_top >= right_conn_min_y - 100 else sheet_w - 200
    cur_x, shelf_min_y = row_left, shelf_top
    for blk in blocks:
        ax1, _, ax2, ay2 = _block_box(blk.parts, cfg, pad_to_net)
        if cur_x + (ax2 - ax1) > row_right and cur_x > row_left:
            shelf_top = shelf_min_y = _snap_down(shelf_min_y - 100, grid)
            row_left = center_left if shelf_top >= left_conn_min_y - 100 else 200
            row_right = center_right if shelf_top >= right_conn_min_y - 100 else sheet_w - 200
            cur_x = row_left
        base_shifted = _shift_block(
            blk.parts, _snap_up(cur_x - ax1, grid), _snap_down(shelf_top - ay2, grid)
        )
        sbox = _block_box(base_shifted, cfg, pad_to_net)
        cur_x, shelf_min_y = _snap_up(sbox[2] + 100, grid), min(shelf_min_y, sbox[1])
        if blk.anchor_ref in moves:
            mdx, mdy = moves[blk.anchor_ref]
            placed_all.extend(_shift_block(base_shifted, _snap(mdx, grid), _snap(mdy, grid)))
        else:
            placed_all.extend(base_shifted)
    return tuple(placed_all)


def _fits_sheet(placed: Sequence[Placed], p2n: Mapping[PadKey, str], cfg: LayoutConfig) -> bool:
    if not placed:
        return True
    b = geom.merge_boxes([_alley(p, p2n, cfg) for p in placed])
    return b[0] >= 50 and b[1] >= 100 and b[2] <= cfg.sheet[0] - 50 and b[3] <= cfg.sheet[1]


def place(
    board: Board,
    groups: Groups,
    choices: Mapping[str, Choice],
    names: Sequence[NetName],
    moves: Mapping[str, tuple[int, int]],
    cfg: LayoutConfig,
) -> tuple[Placed, ...]:
    """Lay out all parts of a board on a single schematic sheet."""
    _ = groups
    conns, decaps, blocks, p2n = _build_blocks(board, choices, names, cfg)
    return _pack_sheet(conns, decaps, blocks, choices, moves, p2n, cfg)


def place_sheets(
    board: Board,
    groups: Groups,
    choices: Mapping[str, Choice],
    names: Sequence[NetName],
    moves: Mapping[str, tuple[int, int]],
    cfg: LayoutConfig,
) -> tuple[tuple[Placed, ...], ...]:
    """Partition a board across sheets (<= 100 parts & fitting bounds, never splitting blocks)."""
    _ = groups
    conns, decaps, blocks, p2n = _build_blocks(board, choices, names, cfg)
    total = len(conns) + sum(len(v) for v in decaps.values()) + sum(len(b.parts) for b in blocks)
    if total <= MAX_PARTS_PER_SHEET:
        single = _pack_sheet(conns, decaps, blocks, choices, moves, p2n, cfg)
        if _fits_sheet(single, p2n, cfg) or len(blocks) <= 1:
            return (single,)

    sheets: list[tuple[Placed, ...]] = []
    cur_c, cur_d = list(conns), dict(decaps)
    cur_b: list[_Block] = []
    cur_n = len(cur_c) + sum(len(v) for v in cur_d.values())
    for blk in blocks:
        has_cur = bool(cur_b or cur_c or cur_d)
        too_many = cur_n + len(blk.parts) > MAX_PARTS_PER_SHEET
        cand = (
            _pack_sheet(cur_c, cur_d, [*cur_b, blk], choices, moves, p2n, cfg)
            if has_cur and not too_many
            else None
        )
        if has_cur and (too_many or (cand is not None and not _fits_sheet(cand, p2n, cfg))):
            sheets.append(_pack_sheet(cur_c, cur_d, cur_b, choices, moves, p2n, cfg))
            cur_c, cur_d, cur_b, cur_n = [], {}, [], 0
        cur_b.append(blk)
        cur_n += len(blk.parts)
    if cur_b or cur_c or cur_d:
        sheets.append(_pack_sheet(cur_c, cur_d, cur_b, choices, moves, p2n, cfg))
    return tuple(sheets)
