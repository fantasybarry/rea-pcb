"""Tests for report.py, pipeline.py, and cli.py."""

from __future__ import annotations

import hashlib
import json
import socket
from pathlib import Path

import pytest
from conftest import strip_answers

from rea_pcb import checks as checks_mod
from rea_pcb import pipeline
from rea_pcb.board import read_board
from rea_pcb.cli import main
from rea_pcb.layout import LayoutConfig
from rea_pcb.report import Answers, load_mapping, save_mapping
from rea_pcb.symbols import load_symbols


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_generate_stripped(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    board = strip_answers(read_board(HL_PCB))
    syms = load_symbols([], [HL_SCH], tmp_path / "lib")
    out = tmp_path / "out"
    rep = pipeline.generate(board, syms, {}, Answers(), out, LayoutConfig())
    assert rep.ok
    assert rep.altium_verified is False
    sym_qs = {q["ref"] for q in rep.questions if q["kind"] == "symbol"}
    assert sym_qs == {"U1", "U2", "U3"}
    net_qs = {q["name"] for q in rep.questions if q["kind"] == "net"}
    assert "GND" in net_qs
    assert (out / f"{board.name}.SchDoc").exists()
    assert (out / f"{board.name}.svg").exists()
    assert (out / "report.json").exists()


def test_end_to_end(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    code = main([str(HL_PCB), "--ref-sch", str(HL_SCH), "-o", str(out)])
    assert code == 0
    assert (out / "HL1111_B1.SchDoc").exists()
    assert (out / "HL1111_B1.svg").exists()
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["altium_verified"] is False
    assert rep["checks"] == []
    for key in ("decisions", "nets", "warnings", "questions", "checks", "seconds"):
        assert key in rep


def test_failed_gate_writes_no_schdoc(
    monkeypatch: pytest.MonkeyPatch,
    HL_PCB: Path,
    HL_SCH: Path,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        pipeline,
        "check_netlist",
        lambda expected, view: ("Planted netlist mismatch on R1.1",),
    )
    out = tmp_path / "out"
    code = main([str(HL_PCB), "--ref-sch", str(HL_SCH), "-o", str(out)])
    assert code == 1
    assert list(out.glob("*.SchDoc")) == []
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert "Planted netlist mismatch on R1.1" in rep["checks"]
    assert checks_mod.check_netlist is not None


def test_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.PcbDoc"
    bad.write_bytes(b"not a pcb")
    out = tmp_path / "out"
    code = main([str(bad), "-o", str(out)])
    assert code == 2
    err = capsys.readouterr().err
    assert "not an Altium PCB" in err
    assert "Traceback" not in err


def test_answers_change_result(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    board = strip_answers(read_board(HL_PCB))
    syms = load_symbols([], [HL_SCH], tmp_path / "lib")
    answers = Answers(
        symbols={
            "U3": "V_MCP1703T-3302E_DB _SOT223",
            "U2": "MOSFET-N ZVN4206G SOT223",
        }
    )
    out = tmp_path / "out"
    rep = pipeline.generate(board, syms, {}, answers, out, LayoutConfig())
    assert rep.ok
    sym_qs = {q["ref"] for q in rep.questions if q["kind"] == "symbol"}
    assert "U3" not in sym_qs
    assert "U2" not in sym_qs

    mapping_file = tmp_path / "mapping.json"
    choices = pipeline.resolve_choices(board, syms, {}, answers)
    saved = save_mapping(mapping_file, {}, board, choices, answers)
    reloaded = load_mapping(mapping_file)
    assert reloaded == saved
    assert reloaded.get("U3|TLE4264G") == "V_MCP1703T-3302E_DB _SOT223"
    # U2 is damaged ("破损  SOT223") and must NEVER be saved to the mapping file.
    assert len(reloaded) == 1


def test_input_unchanged(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    pcb_before = _sha256(HL_PCB)
    sch_before = _sha256(HL_SCH)
    out = tmp_path / "out"
    assert main([str(HL_PCB), "--ref-sch", str(HL_SCH), "-o", str(out)]) == 0
    assert _sha256(HL_PCB) == pcb_before
    assert _sha256(HL_SCH) == sch_before


def test_offline(
    monkeypatch: pytest.MonkeyPatch,
    HL_PCB: Path,
    HL_SCH: Path,
    tmp_path: Path,
) -> None:
    def _deny_network(*args: object, **kwargs: object) -> object:
        raise RuntimeError("Network disabled in test")

    monkeypatch.setattr(socket, "socket", _deny_network)
    out = tmp_path / "out"
    code = main([str(HL_PCB), "--ref-sch", str(HL_SCH), "-o", str(out)])
    assert code == 0


def test_failed_gate_removes_stale_output(
    monkeypatch: pytest.MonkeyPatch, HL_PCB: Path, HL_SCH: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    for name in ("HL1111_B1.SchDoc", "HL1111_B1.svg", "HL1111_B1_2.SchDoc"):
        (out / name).write_text("old run")
    (out / "HL1111_B1_mine.SchDoc").write_text("user file")
    monkeypatch.setattr(pipeline, "check_netlist", lambda expected, view: ("planted",))
    assert main([str(HL_PCB), "--ref-sch", str(HL_SCH), "-o", str(out)]) == 1
    assert sorted(p.name for p in out.iterdir()) == ["HL1111_B1_mine.SchDoc", "report.json"]


def test_internal_error_is_reported_without_traceback(
    monkeypatch: pytest.MonkeyPatch, HL_PCB: Path, tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("writer exploded")

    monkeypatch.setattr("rea_pcb.cli.generate", _boom)
    assert main([str(HL_PCB), "-o", str(tmp_path / "out")]) == 3
    err = capsys.readouterr().err
    assert "writer exploded" in err and "Traceback" not in err
