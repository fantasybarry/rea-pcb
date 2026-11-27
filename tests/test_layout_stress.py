"""Stress tests verifying zero text overlaps across diverse, unseen board topologies."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from conftest import strip_answers
from shapely.geometry import box

from rea_pcb.board import read_board
from rea_pcb.copper import find_groups
from rea_pcb.geometry import find_svg_text_overlaps
from rea_pcb.layout import LayoutConfig
from rea_pcb.model import Board, Copper, Part
from rea_pcb.pipeline import generate
from rea_pcb.report import Answers
from rea_pcb.sch_reader import read_sch
from rea_pcb.symbols import Symbol, load_symbols


def _assert_clean_generation(
    board: Board,
    symbols: Sequence[Symbol],
    out: Path,
    cfg: LayoutConfig | None = None,
) -> None:
    rep = generate(board, symbols, {}, Answers(), out, cfg or LayoutConfig())
    assert rep.ok, f"Gate failed on {board.name}: {rep.checks}"
    sch_files = sorted(out.glob("*.SchDoc"))
    svg_files = sorted(out.glob("*.svg"))
    assert sch_files and len(sch_files) == len(svg_files)
    view = read_sch(sch_files)
    assert view.groups == find_groups(board)
    for svg_path in svg_files:
        overlaps = find_svg_text_overlaps(svg_path.read_text(encoding="utf-8"))
        assert overlaps == (), f"{svg_path.name} has SVG text overlaps: {overlaps}"


def test_stripped_hl1111_zero_svg_overlaps(HL_PCB: Path, HL_SCH: Path, tmp_path: Path) -> None:
    """Stripped HL1111_B1 mixes library symbols, generic boxes (U2/U3), and suggested rails."""
    board = strip_answers(read_board(HL_PCB))
    syms = load_symbols([], [HL_SCH], tmp_path / "lib")
    _assert_clean_generation(board, syms, tmp_path / "out")


def test_dense_20pin_connector_mixed_power_and_long_nets(tmp_path: Path) -> None:
    """20-pin connector with alternating long signal net names and 4 power rails."""
    conn_pads = tuple(str(i) for i in range(1, 21))
    u1_pads = tuple(str(i) for i in range(1, 13))
    parts = [
        Part("J1", "主接口连接器 2x10", "HDR_20", conn_pads, None, 0.0, 0.0),
        Part("U1", "STM32F407VGT6 LQFP", "QFP", u1_pads, None, 500.0, 0.0),
    ]
    copper: list[Copper] = []
    power_rails = ["GND", "VCC_3V3", "VCC_5V", "VCC_24V"]
    sig_idx = 0
    for pin in range(1, 21):
        y = pin * 40
        if pin % 2 == 0:
            rail = power_rails[(pin // 2 - 1) % len(power_rails)]
            rx = 2000 + power_rails.index(rail) * 200
            copper.append(Copper(box(rx, 0, rx + 20, 1000), frozenset({1}), None, rail))
            copper.append(
                Copper(box(rx, y, rx + 10, y + 10), frozenset({1}), ("J1", str(pin)), rail)
            )
        else:
            sig_idx += 1
            net_name = f"MOTOR_PHASE_SENSE_CH{sig_idx:02d}"
            copper.append(Copper(box(0, y, 600, y + 10), frozenset({1}), None, net_name))
            copper.append(
                Copper(box(0, y, 10, y + 10), frozenset({1}), ("J1", str(pin)), net_name)
            )
            if sig_idx <= 10:
                copper.append(
                    Copper(box(500, y, 510, y + 10), frozenset({1}), ("U1", str(sig_idx)), net_name)
                )

    for idx, rail in enumerate(power_rails):
        rx = 2000 + idx * 200
        c_ref = f"C{idx + 1}"
        comment = f"贴片电容 10uF 50V #{idx + 1}"
        parts.append(Part(c_ref, comment, "1206", ("1", "2"), None, 300.0, float(idx * 50)))
        copper.append(Copper(box(rx, 800, rx + 10, 810), frozenset({1}), (c_ref, "1"), rail))
        copper.append(Copper(box(2000, 850, 2010, 860), frozenset({1}), (c_ref, "2"), "GND"))
    copper.append(Copper(box(2000, 900, 2010, 910), frozenset({1}), ("U1", "11"), "GND"))
    copper.append(Copper(box(2200, 900, 2210, 910), frozenset({1}), ("U1", "12"), "VCC_3V3"))

    board = Board("DENSE_CONN20", tuple(parts), tuple(copper))
    _assert_clean_generation(board, (), tmp_path / "out")


def test_long_chinese_comments_and_multi_rail_decaps(HL_SCH: Path, tmp_path: Path) -> None:
    """Mix of library passives, long Chinese comments, 3 power rails, and 2 generic ICs."""
    syms = load_symbols([], [HL_SCH], tmp_path / "lib")
    pads8 = tuple(str(i) for i in range(1, 9))
    parts: list[Part] = [
        Part("U1", "未知主控芯片 破损需实测确认", "QFN16", pads8, None, 100.0, 100.0),
        Part("U2", "隔离驱动芯片 SOP8 耐压2500V", "SOP8", pads8, None, 400.0, 100.0),
    ]
    copper: list[Copper] = [
        Copper(box(0, 0, 5000, 10), frozenset({1}), None, "GND"),
        Copper(box(0, 50, 5000, 60), frozenset({1}), None, "VCC_3V3"),
        Copper(box(0, 100, 5000, 110), frozenset({1}), None, "VCC_5V"),
        Copper(box(0, 150, 5000, 160), frozenset({1}), None, "VCC_24V"),
    ]
    rails = ["VCC_3V3", "VCC_5V", "VCC_24V"]
    for i in range(12):
        ref = f"C{i + 1}"
        rail = rails[i % 3]
        ry = 50 + (i % 3) * 50
        comment = f"贴片电解电容 100uF 50V ±10% 耐高温{i + 1}"
        parts.append(Part(ref, comment, "1206", ("1", "2"), None, float(i * 20), 0.0))
        x0 = i * 30
        copper.append(Copper(box(x0, ry, x0 + 10, ry + 10), frozenset({1}), (ref, "1"), rail))
        copper.append(Copper(box(x0, 0, x0 + 10, 10), frozenset({1}), (ref, "2"), "GND"))

    copper.append(Copper(box(100, 0, 110, 10), frozenset({1}), ("U1", "1"), "GND"))
    copper.append(Copper(box(100, 50, 110, 60), frozenset({1}), ("U1", "2"), "VCC_3V3"))
    copper.append(Copper(box(200, 0, 210, 10), frozenset({1}), ("U2", "1"), "GND"))
    copper.append(Copper(box(200, 150, 210, 160), frozenset({1}), ("U2", "2"), "VCC_24V"))
    for k in range(3, 9):
        sig = f"DRV_CTRL_SIGNAL_{k}"
        sy = 300 + k * 30
        r_ref = f"R{k}"
        r_comment = f"精密贴片电阻 4.7K ±1% (472) 通道{k}"
        parts.append(Part(r_ref, r_comment, "0603", ("1", "2"), None, 250.0, float(sy)))
        copper.append(Copper(box(0, sy, 500, sy + 10), frozenset({1}), None, sig))
        copper.append(Copper(box(50, sy, 60, sy + 10), frozenset({1}), ("U1", str(k)), sig))
        copper.append(Copper(box(250, sy, 260, sy + 10), frozenset({1}), (r_ref, "1"), sig))
        copper.append(Copper(box(450, sy, 460, sy + 10), frozenset({1}), ("U2", str(k)), sig))
        copper.append(Copper(box(250, 0, 260, 10), frozenset({1}), (r_ref, "2"), "GND"))

    board = Board("LONG_CJK_MULTI", tuple(parts), tuple(copper))
    _assert_clean_generation(board, syms, tmp_path / "out")


def test_150_part_board_on_default_a3_sheets_zero_overlaps(tmp_path: Path) -> None:
    """Large 150-part board on default A3 (15000x9500) must auto-split with zero overlaps."""
    from test_sheets import _synthetic_150_part_board

    board = _synthetic_150_part_board()
    _assert_clean_generation(board, (), tmp_path / "out", LayoutConfig())
