"""Shared data structures and lightweight domain helpers for rea-pcb."""

from __future__ import annotations

import re
from dataclasses import dataclass

from shapely.geometry.base import BaseGeometry

PadKey = tuple[str, str]
Groups = frozenset[frozenset[PadKey]]

CONNECTOR_PREFIXES: frozenset[str] = frozenset({"J", "CN", "P", "NC"})

_PREFIX_RE = re.compile(r"^[A-Za-z]+")
_NATURAL_CHUNK_RE = re.compile(r"(\d+)")


class BoardError(Exception):
    """Raised when an input PCB file is invalid or unsupported."""


@dataclass(frozen=True)
class Copper:
    """A single copper geometry element on one or more PCB layers."""

    shape: BaseGeometry
    layers: frozenset[int]
    pad: PadKey | None
    net: str | None


@dataclass(frozen=True)
class Part:
    """A component placed on the PCB."""

    ref: str
    comment: str
    footprint: str
    pads: tuple[str, ...]
    source_symbol: str | None
    x: float
    y: float


@dataclass(frozen=True)
class Board:
    """Normalized representation of a PCB read from a .PcbDoc file."""

    name: str
    parts: tuple[Part, ...]
    copper: tuple[Copper, ...]


def ref_prefix(ref: str) -> str:
    """Return the uppercase leading alphabetic prefix of a designator (e.g. 'U44' -> 'U')."""
    m = _PREFIX_RE.match(ref.strip())
    return m.group(0).upper() if m else ""


def natural_key(text: str) -> tuple[tuple[int, int | str], ...]:
    """Return a deterministic natural-sort key splitting numeric and text chunks."""
    return tuple(
        (0, int(chunk)) if chunk.isdigit() else (1, chunk.upper())
        for chunk in _NATURAL_CHUNK_RE.split(text)
        if chunk
    )


def is_damaged_comment(comment: str) -> bool:
    """Return True if a component comment marks the physical part as damaged."""
    return comment.strip().startswith("破损")
