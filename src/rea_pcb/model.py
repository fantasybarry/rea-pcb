"""Shared data structures for rea-pcb."""

from __future__ import annotations

from dataclasses import dataclass

from shapely.geometry.base import BaseGeometry

PadKey = tuple[str, str]
Groups = frozenset[frozenset[PadKey]]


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
