"""Sheet packing, shelf placement, and multi-sheet partitioning for schematic blocks."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace

from rea_pcb import geometry as geom
from rea_pcb.blocks import (
    Block,
    LayoutConfig,
    alley_box,
    build_blocks,
    full_box,
    make_placed,
    snap,
    text_box,
)
from rea_pcb.geometry import Rect
from rea_pcb.model import Board, Groups, PadKey, Part, natural_key
from rea_pcb.names import NetName
from rea_pcb.sch_writer import Placed
from rea_pcb.symbols import Choice

logger = logging.getLogger(__name__)

MAX_PARTS_PER_SHEET = 100

__all__ = [
    "LayoutConfig",
    "MAX_PARTS_PER_SHEET",
    "full_box",
    "place",
    "place_sheets",
    "text_box",
]


def _snap_up(v: int, grid: int) -> int:
    return int(math.ceil(v / grid)) * grid


def _snap_down(v: int, grid: int) -> int:
    return int(math.floor(v / grid)) * grid


def _block_box(
    items: Sequence[Placed], cfg: LayoutConfig, p2n: Mapping[PadKey, str] | None = None
) -> Rect:
    return geom.merge_boxes(
        [full_box(p, cfg) if p2n is None else alley_box(p, p2n, cfg) for p in items]
    )


def _shift_block(items: Sequence[Placed], dx: int, dy: int) -> tuple[Placed, ...]:
    return tuple(replace(p, x=p.x + dx, y=p.y + dy) for p in items)


def _place_connectors(
    connectors: Sequence[Part],
    choices: Mapping[str, Choice],
    pad_to_net: Mapping[PadKey, str],
    cfg: LayoutConfig,
) -> tuple[list[Placed], int, int, int, int]:
    sheet_w, sheet_h = cfg.sheet
    grid = cfg.grid
    placed: list[Placed] = []
    conns_sorted = sorted(connectors, key=lambda p: (p.x, natural_key(p.ref)))
    left_count = (len(conns_sorted) + 1) // 2 if len(conns_sorted) > 1 else len(conns_sorted)
    left_max_x, right_min_x = 400, sheet_w - 400
    left_min_y, right_min_y = sheet_h, sheet_h

    for side_idx, group in enumerate((conns_sorted[:left_count], conns_sorted[left_count:])):
        cursor_y = _snap_down(sheet_h - 400, grid)
        for cp in group:
            proto = make_placed(cp, 1, choices.get(cp.ref))
            ax1, _, ax2, ay2 = alley_box(proto, pad_to_net, cfg)
            x = _snap_up(300 - ax1, grid) if not side_idx else _snap_down(sheet_w - 300 - ax2, grid)
            p = replace(proto, x=x, y=_snap_down(cursor_y - ay2, grid))
            placed.append(p)
            ab = alley_box(p, pad_to_net, cfg)
            if not side_idx:
                left_max_x, left_min_y = max(left_max_x, ab[2]), min(left_min_y, ab[1])
            else:
                right_min_x, right_min_y = min(right_min_x, ab[0]), min(right_min_y, ab[1])
            cursor_y = ab[1] - 200
    return placed, left_max_x, right_min_x, left_min_y, right_min_y


def _place_decaps(
    decaps: Mapping[str, Sequence[Part]],
    center_left: int,
    center_right: int,
    choices: Mapping[str, Choice],
    pad_to_net: Mapping[PadKey, str],
    cfg: LayoutConfig,
) -> tuple[list[Placed], int]:
    sheet_h, grid = cfg.sheet[1], cfg.grid
    if not decaps:
        return [], _snap_down(sheet_h - 300, grid)

    placed: list[Placed] = []
    max_ay2 = max(
        alley_box(make_placed(d, 1, choices.get(d.ref)), pad_to_net, cfg)[3]
        for pl in decaps.values()
        for d in pl
    )
    row_y = _snap_down(sheet_h - 200 - max_ay2, grid)
    cur_x, min_y_seen = center_left, row_y
    for rail in sorted(decaps, key=lambda r: (-len(decaps[r]), r)):
        for dp in sorted(decaps[rail], key=lambda p: natural_key(p.ref)):
            proto = make_placed(dp, 1, choices.get(dp.ref))
            ax1, _, ax2, ay2 = alley_box(proto, pad_to_net, cfg)
            if cur_x + (ax2 - ax1) > center_right and cur_x > center_left:
                cur_x, row_y = center_left, _snap_down(min_y_seen - 100 - ay2, grid)
            p = replace(proto, x=_snap_up(cur_x - ax1, grid), y=snap(row_y, grid))
            placed.append(p)
            ab = alley_box(p, pad_to_net, cfg)
            cur_x, min_y_seen = _snap_up(ab[2] + 100, grid), min(min_y_seen, ab[1])
        cur_x += 100
    return placed, _snap_down(min_y_seen - 100, grid)


def _pack_sheet(
    connectors: Sequence[Part],
    decaps: Mapping[str, Sequence[Part]],
    blocks: Sequence[Block],
    choices: Mapping[str, Choice],
    moves: Mapping[str, tuple[int, int]],
    pad_to_net: Mapping[PadKey, str],
    cfg: LayoutConfig,
) -> tuple[Placed, ...]:
    sheet_w, grid = cfg.sheet[0], cfg.grid
    placed_all, left_max_x, right_min_x, left_min_y, right_min_y = _place_connectors(
        connectors, choices, pad_to_net, cfg
    )
    center_left = _snap_up(left_max_x + 100, grid)
    center_right = _snap_down(right_min_x - 100, grid)
    decap_placed, shelf_top = _place_decaps(
        decaps, center_left, center_right, choices, pad_to_net, cfg
    )
    placed_all.extend(decap_placed)

    row_left = center_left if shelf_top >= left_min_y - 100 else 200
    row_right = center_right if shelf_top >= right_min_y - 100 else sheet_w - 200
    cur_x, shelf_min_y = row_left, shelf_top
    for blk in blocks:
        ax1, _, ax2, ay2 = _block_box(blk.parts, cfg, pad_to_net)
        if cur_x + (ax2 - ax1) > row_right and cur_x > row_left:
            shelf_top = shelf_min_y = _snap_down(shelf_min_y - 100, grid)
            row_left = center_left if shelf_top >= left_min_y - 100 else 200
            row_right = center_right if shelf_top >= right_min_y - 100 else sheet_w - 200
            cur_x = row_left
        base = _shift_block(
            blk.parts, _snap_up(cur_x - ax1, grid), _snap_down(shelf_top - ay2, grid)
        )
        sbox = _block_box(base, cfg, pad_to_net)
        cur_x, shelf_min_y = _snap_up(sbox[2] + 100, grid), min(shelf_min_y, sbox[1])
        if blk.anchor_ref in moves:
            mdx, mdy = moves[blk.anchor_ref]
            placed_all.extend(_shift_block(base, snap(mdx, grid), snap(mdy, grid)))
        else:
            placed_all.extend(base)
    return tuple(placed_all)


def _fits_sheet(placed: Sequence[Placed], p2n: Mapping[PadKey, str], cfg: LayoutConfig) -> bool:
    if not placed:
        return True
    b = geom.merge_boxes([alley_box(p, p2n, cfg) for p in placed])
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
    conns, decaps, blocks, p2n = build_blocks(board, choices, names, cfg)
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
    conns, decaps, blocks, p2n = build_blocks(board, choices, names, cfg)
    total = len(conns) + sum(len(v) for v in decaps.values()) + sum(len(b.parts) for b in blocks)
    if total <= MAX_PARTS_PER_SHEET:
        single = _pack_sheet(conns, decaps, blocks, choices, moves, p2n, cfg)
        if _fits_sheet(single, p2n, cfg) or len(blocks) <= 1:
            return (single,)

    sheets: list[tuple[Placed, ...]] = []
    cur_c, cur_d = list(conns), dict(decaps)
    cur_b: list[Block] = []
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
