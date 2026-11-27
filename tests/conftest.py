"""Shared pytest fixtures and helpers for rea-pcb tests."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from rea_pcb.model import Board

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def _find_sample(pattern: str) -> Path | None:
    if not SAMPLES_DIR.exists():
        return None
    matches = sorted(SAMPLES_DIR.glob(pattern))
    return matches[0] if matches else None


@pytest.fixture(scope="session")
def HL_PCB() -> Path:
    path = _find_sample("*HL1111*.PcbDoc") or _find_sample("*HL1111*.pcbdoc")
    if path is None:
        pytest.skip("HL1111_B1 .PcbDoc sample not present in samples/")
    return path


@pytest.fixture(scope="session")
def HL_SCH() -> Path:
    path = _find_sample("*HL1111*.SchDoc") or _find_sample("*HL1111*.schdoc")
    if path is None:
        pytest.skip("HL1111_B1 .SchDoc sample not present in samples/")
    return path


@pytest.fixture(scope="session")
def BG0249() -> Path:
    path = _find_sample("*BG0249*.PcbDoc") or _find_sample("*BG0249*.pcbdoc")
    if path is None:
        pytest.skip("BG0249 .PcbDoc sample not present in samples/")
    return path


def strip_answers(board: Board) -> Board:
    """Return a copy of board with all declared nets and source symbols removed."""
    return replace(
        board,
        parts=tuple(replace(p, source_symbol=None) for p in board.parts),
        copper=tuple(replace(c, net=None) for c in board.copper),
    )
