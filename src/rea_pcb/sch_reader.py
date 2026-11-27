"""Independent Altium .SchDoc reader built directly on olefile (no altium-monkey)."""

from __future__ import annotations

import logging
import struct
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import olefile

from rea_pcb.model import Groups, PadKey

logger = logging.getLogger(__name__)

_Point = tuple[int, int]
_SheetPoint = tuple[int, int, int]
_Node = tuple[str, object]


@dataclass(frozen=True)
class DrawnPin:
    """A component pin drawn on a schematic sheet (10-mil stored coordinates)."""

    key: PadKey
    x: int
    y: int
    hidden: bool


@dataclass(frozen=True)
class RawPart:
    """A component record read directly from a .SchDoc FileHeader stream."""

    ref: str
    lib: str
    part_count: int
    library_path: str
    comment: str
    x: int
    y: int


@dataclass(frozen=True)
class SchView:
    """Electrical connectivity and placed objects read from one or more .SchDoc sheets."""

    pins: tuple[DrawnPin, ...]
    parts: tuple[RawPart, ...]
    groups: Groups
    names: Mapping[frozenset[PadKey], str]


class _UnionFind:
    def __init__(self) -> None:
        self._parent: dict[_Node, _Node] = {}

    def find(self, x: _Node) -> _Node:
        if x not in self._parent:
            self._parent[x] = x
            return x
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[x] != root:
            nxt = self._parent[x]
            self._parent[x] = root
            x = nxt
        return root

    def union(self, a: _Node, b: _Node) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._parent[rb] = ra


def _decode_bytes(raw: bytes) -> str:
    try:
        return raw.decode("gbk")
    except UnicodeDecodeError:
        return raw.decode("latin1", errors="replace")


def _field(rec: Mapping[str, bytes], key: str) -> str:
    utf8_key = f"%UTF8%{key}"
    if utf8_key in rec:
        return rec[utf8_key].decode("utf-8", errors="replace")
    if key in rec:
        return _decode_bytes(rec[key])
    return ""


def _int_field(rec: Mapping[str, bytes], key: str, default: int = 0) -> int:
    raw = rec.get(key)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _parse_file_header(path: Path) -> list[dict[str, bytes]]:
    with olefile.OleFileIO(str(path)) as ole:
        data = ole.openstream("FileHeader").read()

    records: list[dict[str, bytes]] = []
    offset = 0
    total = len(data)
    while offset + 4 <= total:
        header = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        length = header & 0x00FFFFFF
        is_binary = bool((header >> 24) & 0x01)
        payload = data[offset : offset + length]
        offset += length
        if is_binary:
            records.append({})
            continue
        rec: dict[str, bytes] = {}
        for token in payload.rstrip(b"\x00").split(b"|"):
            if b"=" in token:
                k, v = token.split(b"=", 1)
                rec[k.decode("latin1")] = v
        records.append(rec)
    return records


def _pin_hotspot(px: int, py: int, length: int, conglomerate: int) -> _Point:
    direction = conglomerate & 3
    if direction == 0:
        return (px + length, py)
    if direction == 1:
        return (px, py + length)
    if direction == 2:
        return (px - length, py)
    return (px, py - length)


def _point_on_segment(pt: _Point, a: _Point, b: _Point) -> bool:
    px, py = pt
    x1, y1 = a
    x2, y2 = b
    if px < min(x1, x2) or px > max(x1, x2) or py < min(y1, y2) or py > max(y1, y2):
        return False
    # Exact integer collinearity check (cross product == 0)
    return (x2 - x1) * (py - y1) == (y2 - y1) * (px - x1)


def read_sch(paths: Sequence[Path]) -> SchView:
    """Read one or more .SchDoc files and reconstruct their netlist independently."""
    all_parts: list[RawPart] = []
    all_pins: list[DrawnPin] = []
    uf = _UnionFind()
    all_pad_keys: set[PadKey] = set()
    port_names: list[tuple[_Node, str]] = []
    label_names: list[tuple[_Node, str]] = []

    for sheet_idx, path in enumerate(paths):
        records = _parse_file_header(Path(path))

        # Index designators and comments by owner component record index (OwnerIndex + 1).
        designators: dict[int, str] = {}
        comments: dict[int, str] = {}
        for rec in records:
            rtype = rec.get("RECORD", b"")
            if rtype == b"34":
                comp_idx = _int_field(rec, "OwnerIndex", -1) + 1
                designators[comp_idx] = _field(rec, "Text").strip()
            elif rtype == b"41" and _field(rec, "Name") == "Comment":
                comp_idx = _int_field(rec, "OwnerIndex", -1) + 1
                comments[comp_idx] = _field(rec, "Text").strip()

        comp_info: dict[int, tuple[str, int]] = {}
        for idx, rec in enumerate(records):
            if rec.get("RECORD") != b"1":
                continue
            ref = designators.get(idx, "")
            current_part_id = _int_field(rec, "CurrentPartId", 1)
            comp_info[idx] = (ref, current_part_id)
            all_parts.append(
                RawPart(
                    ref=ref,
                    lib=_field(rec, "LibReference"),
                    part_count=_int_field(rec, "PartCount", 1),
                    library_path=_field(rec, "LibraryPath"),
                    comment=comments.get(idx, ""),
                    x=_int_field(rec, "Location.X", 0),
                    y=_int_field(rec, "Location.Y", 0),
                )
            )

        wire_segments: list[tuple[_Point, _Point]] = []
        interior_connectors: set[_Point] = set()

        for rec in records:
            rtype = rec.get("RECORD", b"")
            if rtype == b"2":
                comp_idx = _int_field(rec, "OwnerIndex", -1) + 1
                if comp_idx not in comp_info:
                    continue
                ref, current_part_id = comp_info[comp_idx]
                owner_part_raw = rec.get("OwnerPartId")
                if owner_part_raw not in (None, b""):
                    owner_part_id = _int_field(rec, "OwnerPartId", 0)
                    if owner_part_id not in (0, -1, current_part_id):
                        continue
                px = _int_field(rec, "Location.X", 0)
                py = _int_field(rec, "Location.Y", 0)
                plen = _int_field(rec, "PinLength", 0)
                cong = _int_field(rec, "PinConglomerate", 0)
                hx, hy = _pin_hotspot(px, py, plen, cong)
                key: PadKey = (ref, _field(rec, "Designator").strip())
                pin = DrawnPin(key=key, x=hx, y=hy, hidden=bool(cong & 4))
                all_pins.append(pin)
                all_pad_keys.add(key)
                interior_connectors.add((hx, hy))
                uf.union(("PAD", key), ("PT", (sheet_idx, hx, hy)))

            elif rtype == b"27":
                count = _int_field(rec, "LocationCount", 0)
                pts = [
                    (_int_field(rec, f"X{k}", 0), _int_field(rec, f"Y{k}", 0))
                    for k in range(1, count + 1)
                ]
                if pts:
                    # Altium joins a wire end that lands mid-wire (a T) without a junction.
                    interior_connectors.update((pts[0], pts[-1]))
                for a, b in zip(pts, pts[1:], strict=False):
                    wire_segments.append((a, b))
                    uf.union(("PT", (sheet_idx, a[0], a[1])), ("PT", (sheet_idx, b[0], b[1])))

            elif rtype == b"29":
                jx = _int_field(rec, "Location.X", 0)
                jy = _int_field(rec, "Location.Y", 0)
                interior_connectors.add((jx, jy))

            elif rtype == b"17":
                px = _int_field(rec, "Location.X", 0)
                py = _int_field(rec, "Location.Y", 0)
                text = _field(rec, "Text").strip()
                if text:
                    pt_node: _Node = ("PT", (sheet_idx, px, py))
                    net_node: _Node = ("NET", text)
                    uf.union(pt_node, net_node)
                    interior_connectors.add((px, py))
                    port_names.append((net_node, text))

            elif rtype == b"25":
                lx = _int_field(rec, "Location.X", 0)
                ly = _int_field(rec, "Location.Y", 0)
                text = _field(rec, "Text").strip()
                if text:
                    pt_node = ("PT", (sheet_idx, lx, ly))
                    net_node = ("NET", text)
                    uf.union(pt_node, net_node)
                    interior_connectors.add((lx, ly))
                    label_names.append((net_node, text))

        # Join wire ends, junctions, pins, ports and net labels on a wire segment's interior.
        for a, b in wire_segments:
            node_a: _Node = ("PT", (sheet_idx, a[0], a[1]))
            for pt in interior_connectors:
                if pt != a and pt != b and _point_on_segment(pt, a, b):
                    uf.union(node_a, ("PT", (sheet_idx, pt[0], pt[1])))

    by_root: dict[_Node, set[PadKey]] = defaultdict(set)
    for key in all_pad_keys:
        by_root[uf.find(("PAD", key))].add(key)

    root_to_name: dict[_Node, str] = {}
    for net_node, text in sorted(label_names, key=lambda x: x[1]):
        root = uf.find(net_node)
        root_to_name.setdefault(root, text)
    for net_node, text in sorted(port_names, key=lambda x: x[1]):
        root = uf.find(net_node)
        root_to_name[root] = text

    groups_list: list[frozenset[PadKey]] = []
    names: dict[frozenset[PadKey], str] = {}
    for root, keys in by_root.items():
        grp = frozenset(keys)
        groups_list.append(grp)
        if root in root_to_name:
            names[grp] = root_to_name[root]

    logger.debug(
        "Read %d sheets: %d parts, %d groups", len(paths), len(all_parts), len(groups_list)
    )
    return SchView(
        pins=tuple(all_pins),
        parts=tuple(all_parts),
        groups=frozenset(groups_list),
        names=names,
    )
