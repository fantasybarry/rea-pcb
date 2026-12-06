"""Compute electrical connectivity (pad groups) from PCB copper geometry."""

from __future__ import annotations

import logging
from collections import defaultdict

from shapely import STRtree

from rea_pcb.model import Board, Groups, PadKey

logger = logging.getLogger(__name__)


class _UnionFind:
    def __init__(self, size: int) -> None:
        self._parent = list(range(size))
        self._rank = [0] * size

    def find(self, x: int) -> int:
        while self._parent[x] != x:
            self._parent[x] = self._parent[self._parent[x]]
            x = self._parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self._rank[ra] < self._rank[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        if self._rank[ra] == self._rank[rb]:
            self._rank[ra] += 1


def _compute_components(
    board: Board,
) -> tuple[dict[int, set[PadKey]], dict[int, int], dict[PadKey, set[int]]]:
    copper = board.copper
    if not copper:
        return {}, {}, {}

    geoms = [c.shape for c in copper]
    tree = STRtree(geoms)
    uf = _UnionFind(len(copper))

    left, right = tree.query(geoms, predicate="intersects")
    for i, j in zip(left.tolist(), right.tolist(), strict=True):
        if i < j and (copper[i].layers & copper[j].layers):
            uf.union(i, j)

    root_pads: dict[int, set[PadKey]] = defaultdict(set)
    root_sizes: dict[int, int] = defaultdict(int)
    pad_roots: dict[PadKey, set[int]] = defaultdict(set)

    for idx, item in enumerate(copper):
        root = uf.find(idx)
        root_sizes[root] += 1
        if item.pad is not None:
            root_pads[root].add(item.pad)
            pad_roots[item.pad].add(root)

    return root_pads, root_sizes, pad_roots


def split_pads(board: Board) -> frozenset[PadKey]:
    """Return pad keys whose physical pads fall into more than one copper component."""
    _, _, pad_roots = _compute_components(board)
    return frozenset(pad for pad, roots in pad_roots.items() if len(roots) > 1)


def _append_unseen_part_pads(
    board: Board,
    groups: list[frozenset[PadKey]],
    seen_pads: set[PadKey],
) -> None:
    for part in board.parts:
        for pad_num in part.pads:
            key: PadKey = (part.ref, pad_num)
            if key not in seen_pads:
                groups.append(frozenset({key}))
                seen_pads.add(key)


def find_groups(board: Board) -> Groups:
    """Compute pad connectivity groups purely from copper geometry."""
    root_pads, root_sizes, pad_roots = _compute_components(board)

    # If a pad key appears in multiple disconnected copper islands, assign it to the largest.
    for pad, roots in pad_roots.items():
        if len(roots) > 1:
            winner = max(roots, key=lambda r: (len(root_pads[r]), root_sizes[r], -r))
            for r in roots:
                if r != winner:
                    root_pads[r].discard(pad)

    groups: list[frozenset[PadKey]] = []
    seen_pads: set[PadKey] = set()
    for pads in root_pads.values():
        if pads:
            groups.append(frozenset(pads))
            seen_pads.update(pads)

    _append_unseen_part_pads(board, groups, seen_pads)
    logger.debug("Found %d copper groups on %s", len(groups), board.name)
    return frozenset(groups)


def declared_groups(board: Board) -> Groups:
    """Compute pad groups from the net names declared on PCB pads."""
    by_net: dict[str, set[PadKey]] = defaultdict(set)
    pad_nets: dict[PadKey, str] = {}

    for item in board.copper:
        if item.pad is not None and item.net is not None:
            by_net[item.net].add(item.pad)
            pad_nets[item.pad] = item.net

    groups: list[frozenset[PadKey]] = [frozenset(pads) for pads in by_net.values() if pads]
    seen_pads: set[PadKey] = set(pad_nets)

    for item in board.copper:
        if item.pad is not None and item.pad not in seen_pads:
            groups.append(frozenset({item.pad}))
            seen_pads.add(item.pad)

    _append_unseen_part_pads(board, groups, seen_pads)
    return frozenset(groups)
