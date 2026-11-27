"""Acceptance tests (Task 11 Step 1)."""

from __future__ import annotations

from pathlib import Path

from conftest import strip_answers

from rea_pcb.board import read_board
from rea_pcb.copper import find_groups
from rea_pcb.layout import LayoutConfig
from rea_pcb.pipeline import generate
from rea_pcb.report import Answers
from rea_pcb.sch_reader import read_sch
from rea_pcb.symbols import load_symbols, normalise


def test_hl1111(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    raw_board = read_board(HL_PCB)
    stripped = strip_answers(raw_board)
    syms = load_symbols([], [HL_SCH], tmp_path / "lib")
    out = tmp_path / "out"

    report = generate(stripped, syms, {}, Answers(), out, LayoutConfig())
    assert report.ok
    assert report.checks == ()

    sch_path = out / f"{stripped.name}.SchDoc"
    assert sch_path.exists()
    view = read_sch([sch_path])
    assert len(view.groups) == 23
    assert view.groups == find_groups(raw_board)

    # Every symbol either matches Barry's original symbol or is flagged in questions.
    flagged = {q["ref"] for q in report.questions if q["kind"] == "symbol"}
    by_ref = {d["ref"]: d for d in report.decisions}
    for part in raw_board.parts:
        chosen = by_ref[part.ref]["symbol"]
        if part.ref in flagged:
            continue
        assert part.source_symbol is not None
        assert chosen is not None
        assert normalise(chosen) == normalise(part.source_symbol)
