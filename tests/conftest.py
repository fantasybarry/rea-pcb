"""Shared pytest fixtures and helpers for rea-pcb tests."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from rea_pcb.model import Board
from rea_pcb.pcb_model import PcbModel
from rea_pcb.scan.align import Aligned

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


@pytest.fixture(scope="session")
def hl_model(HL_PCB: Path) -> PcbModel:
    from rea_pcb.pcb_model import model_from_pcbdoc

    return model_from_pcbdoc(HL_PCB)


@pytest.fixture(scope="session")
def hl_scans(hl_model: PcbModel, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Five synthetic scans of HL1111_B1 with the default SynthConfig."""
    from synth import SynthConfig, render_scans

    return render_scans(hl_model, tmp_path_factory.mktemp("hl_scans"), SynthConfig())


@pytest.fixture(scope="session")
def hl_aligned(hl_scans: Path) -> Aligned:
    """hl_scans aligned into the board frame with the right calibration."""
    from synth import SynthConfig, calibration_for

    from rea_pcb.scan.align import align
    from rea_pcb.scan.scan_io import load_scans

    return align(load_scans(hl_scans), calibration_for(SynthConfig()))


def strip_answers(board: Board) -> Board:
    """Return a copy of board with all declared nets and source symbols removed."""
    return replace(
        board,
        parts=tuple(replace(p, source_symbol=None) for p in board.parts),
        copper=tuple(replace(c, net=None) for c in board.copper),
    )
