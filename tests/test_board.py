"""Tests for board.py."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from rea_pcb.board import check_unique, read_board
from rea_pcb.model import BoardError, Part


def part(ref: str) -> Part:
    return Part(
        ref=ref,
        comment="10K",
        footprint="0603",
        pads=("1", "2"),
        source_symbol=None,
        x=0.0,
        y=0.0,
    )


def test_reads_hl1111(HL_PCB: Path) -> None:
    b = read_board(HL_PCB)
    assert len(b.parts) == 43
    assert sum(c.pad is not None for c in b.copper) == 123
    assert next(p for p in b.parts if p.ref == "C7").comment == "破损"


def test_duplicate_designator_is_an_error() -> None:
    with pytest.raises(BoardError, match="R1"):
        check_unique([part("R1"), part("R1")])


def test_not_an_altium_file(tmp_path: Path) -> None:
    f = tmp_path / "x.PcbDoc"
    f.write_bytes(b"hello")
    with pytest.raises(BoardError, match="not an Altium PCB"):
        read_board(f)


def test_chinese_path(HL_PCB: Path, tmp_path: Path) -> None:
    f = tmp_path / "测试板.PcbDoc"
    shutil.copy(HL_PCB, f)
    assert len(read_board(f).parts) == 43
