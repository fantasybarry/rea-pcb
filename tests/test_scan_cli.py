"""Tests for the `rea-pcb scan` and `rea-pcb calibrate` commands."""

from __future__ import annotations

import hashlib
import json
import socket
from dataclasses import replace
from pathlib import Path

import pytest
from synth import SCAN_NAMES, SynthConfig, render_scans
from test_scan_holes import _free_spots

from rea_pcb.cli import main
from rea_pcb.pcb_model import PcbModel, ViaGeom
from rea_pcb.scan.scan_io import Calibration, load_calibration, save_calibration


def _calibration(tmp: Path) -> Path:
    f = tmp / "scanner-calibration.json"
    save_calibration(f, Calibration("synthetic", 1 / 1.003, 1.0))
    return f


def _sha(folder: Path) -> dict[str, str]:
    return {n: hashlib.sha256((folder / f"{n}.png").read_bytes()).hexdigest() for n in SCAN_NAMES}


def test_scan_end_to_end_offline(
    monkeypatch: pytest.MonkeyPatch, hl_scans: Path, HL_SCH: Path, tmp_path: Path
) -> None:
    before = _sha(hl_scans)

    def _no_network(*args: object, **kwargs: object) -> object:
        raise OSError("network disabled in this test")

    monkeypatch.setattr(socket, "socket", _no_network)
    out = tmp_path / "out"
    code = main(
        [
            "scan",
            str(hl_scans),
            "-o",
            str(out),
            "--calibration",
            str(_calibration(tmp_path)),
            "--scanner",
            "synthetic",
            "--ref-sch",
            str(HL_SCH),
        ]
    )
    assert code == 0
    name = hl_scans.name
    assert (out / f"{name}.PcbDoc").is_file()
    assert list(out.glob(f"{name}*.SchDoc"))  # one sheet, or several when the layout splits
    report = json.loads((out / "scan_report.json").read_text(encoding="utf-8"))
    assert report["altium_verified"] is False
    assert report["person_tasks"] == len(report["flags"])
    assert sorted(p.name for p in (out / "flags").iterdir()) == sorted(
        f"{f['id']}.png" for f in report["flags"]
    )
    assert _sha(hl_scans) == before  # scans are never modified


def test_missing_scan(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "scans").mkdir()
    assert main(["scan", str(tmp_path / "scans"), "-o", str(tmp_path / "out")]) == 2
    err = capsys.readouterr().err
    assert "missing: top" in err and "Traceback" not in err


def test_inner_layer_stop(
    hl_model: PcbModel, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ((x, y),) = _free_spots(hl_model, 1)
    model = replace(hl_model, vias=(*hl_model.vias, ViaGeom(x, y, 24, 12)))
    folder = render_scans(model, tmp_path / "scans", SynthConfig())
    code = main(
        [
            "scan",
            str(folder),
            "-o",
            str(tmp_path / "out"),
            "--calibration",
            str(_calibration(tmp_path)),
            "--scanner",
            "synthetic",
        ]
    )
    assert code == 2
    assert "inner layers suspected: not supported" in capsys.readouterr().err


def test_calibrate_command(hl_scans: Path, HL_PCB: Path, tmp_path: Path) -> None:
    f = tmp_path / "cal.json"
    code = main(
        [
            "calibrate",
            str(hl_scans / "backlit.png"),
            "--board",
            str(HL_PCB),
            "--scanner",
            "flatbed-1",
            "--calibration",
            str(f),
        ]
    )
    assert code == 0
    assert abs(load_calibration(f, "flatbed-1").scale_x - 1 / 1.003) < 0.0005


def test_scanned_board_turned_23_degrees_gets_a_schematic(
    hl_model: PcbModel, HL_SCH: Path, tmp_path: Path
) -> None:
    """Regression: this scanned board left a column of connector pins 100 mil apart with only
    short label stubs; one label flipped below its wire, the flips chained, and the last pin's
    label overlapped its neighbour, so the drawing check refused to write any SchDoc."""
    folder = render_scans(hl_model, tmp_path / "HL1111_B1", SynthConfig(rotation_deg=23.0))
    out = tmp_path / "out"
    code = main(
        [
            "scan",
            str(folder),
            "-o",
            str(out),
            "--calibration",
            str(_calibration(tmp_path)),
            "--scanner",
            "synthetic",
            "--ref-sch",
            str(HL_SCH),
        ]
    )
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["checks"] == []
    assert code == 0 and list(out.glob("HL1111_B1*.SchDoc"))
