"""Command-line interface for rea-pcb."""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

from rea_pcb.board import read_board
from rea_pcb.layout import LayoutConfig
from rea_pcb.model import Board, BoardError
from rea_pcb.pcb_model import model_from_pcbdoc, write_pcb
from rea_pcb.pipeline import generate, resolve_choices
from rea_pcb.report import load_answers, load_mapping, save_mapping
from rea_pcb.scan.assemble import build, load_scan_answers, observe
from rea_pcb.scan.scan_io import calibrate, load_calibration, save_calibration
from rea_pcb.scan.scan_report import write_scan_report
from rea_pcb.symbols import load_symbols

logger = logging.getLogger(__name__)

_CALIBRATION = "scanner-calibration.json"


def _schematic_args(parser: argparse.ArgumentParser) -> None:
    """Options of the .PcbDoc -> .SchDoc step, shared by `rea-pcb BOARD` and `rea-pcb scan`."""
    parser.add_argument(
        "--lib",
        dest="libs",
        action="append",
        default=[],
        type=Path,
        help="Team .SchLib file (repeatable)",
    )
    parser.add_argument(
        "--ref-sch",
        dest="ref_schs",
        action="append",
        default=[],
        type=Path,
        help="Reference .SchDoc file for symbol extraction (repeatable)",
    )
    parser.add_argument(
        "--mapping", type=Path, default=None, help="Saved footprint+value symbol mapping JSON file"
    )
    parser.add_argument(
        "--answers", type=Path, default=None, help="User answers JSON file (symbols, nets, moves)"
    )
    parser.add_argument(
        "-o",
        "--out",
        required=True,
        type=Path,
        help="Output directory for .SchDoc, .svg, and report.json",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rea-pcb",
        description="Turn a redrawn Altium .PcbDoc into a netlist-exact .SchDoc. "
        "Also: `rea-pcb scan FOLDER` (board scans) and `rea-pcb calibrate BACKLIT`.",
    )
    parser.add_argument("board", type=Path, help="Input .PcbDoc file (opened read-only)")
    _schematic_args(parser)
    return parser


def _scan_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rea-pcb scan",
        description="Five flatbed scans of a physical board -> .PcbDoc -> .SchDoc.",
    )
    parser.add_argument(
        "folder", type=Path, help="Folder with top, bottom, bare_top, bare_bottom, backlit images"
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path(_CALIBRATION),
        help=f"Scanner calibration file (default: {_CALIBRATION})",
    )
    parser.add_argument("--scanner", default="default", help="Scanner name in that file")
    parser.add_argument(
        "--dpi", type=float, default=None, help="Scan resolution when the images do not record it"
    )
    parser.add_argument(
        "--pcblib",
        dest="pcblibs",
        action="append",
        default=[],
        type=Path,
        help="Team .PcbLib file (repeatable)",
    )
    parser.add_argument(
        "--scan-answers",
        type=Path,
        default=None,
        help="Answers to the scan's flags (turns, parts, probes)",
    )
    _schematic_args(parser)
    return parser


def _calibrate_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rea-pcb calibrate",
        description="Measure a scanner's scale from a backlit scan of a board we have a PcbDoc of.",
    )
    parser.add_argument("backlit", type=Path, help="Backlit scan of the known board")
    parser.add_argument("--board", required=True, type=Path, help="That board's .PcbDoc")
    parser.add_argument("--scanner", required=True, help="Name to save the calibration under")
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path(_CALIBRATION),
        help=f"Calibration file to update (default: {_CALIBRATION})",
    )
    parser.add_argument(
        "--dpi", type=float, default=None, help="Scan resolution when the image does not record it"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    return parser


def _logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING, format="%(levelname)s: %(message)s"
    )


def _internal(exc: Exception) -> int:
    logger.debug("internal error", exc_info=True)
    print(f"error: internal error, please report: {exc!r}", file=sys.stderr)
    return 3


def _to_schematic(board: Board, args: argparse.Namespace) -> int:
    """The v1 step on a board: symbols, layout, gate, files. Returns the exit code."""
    try:
        saved = load_mapping(args.mapping)
        answers = load_answers(args.answers)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="rea_pcb_syms_") as sym_work:
        try:
            symbols = load_symbols(args.libs, args.ref_schs, Path(sym_work))
        except Exception as exc:
            print(f"error: failed to load symbol libraries: {exc}", file=sys.stderr)
            return 2

        try:
            report = generate(board, symbols, saved, answers, args.out, LayoutConfig())
        except Exception as exc:  # anything here is our bug, not bad input
            return _internal(exc)

        if args.mapping is not None and answers.symbols:
            choices = resolve_choices(board, symbols, saved, answers)
            save_mapping(args.mapping, saved, board, choices, answers)

    if not report.ok:
        for err in report.checks:
            print(f"check failed: {err}", file=sys.stderr)
        return 1

    print(
        f"Generated {board.name} in {args.out} "
        f"({len(report.questions)} question(s), {len(report.warnings)} warning(s), "
        f"{report.seconds:.2f}s) [not verified in Altium]"
    )
    return 0


def _scan(argv: Sequence[str]) -> int:
    args = _scan_parser().parse_args(argv)
    _logging(args.verbose)
    start = time.perf_counter()
    try:
        cal = load_calibration(args.calibration, args.scanner)
        scan_answers = load_scan_answers(args.scan_answers)
        obs = observe(args.folder, cal, args.pcblibs, args.dpi)
    except (BoardError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        return _internal(exc)
    try:
        result = build(obs, scan_answers)
        args.out.mkdir(parents=True, exist_ok=True)
        pcb = args.out / f"{result.model.name}.PcbDoc"
        write_pcb(result.model, pcb)
        report = write_scan_report(obs, result, args.out, time.perf_counter() - start)
        board = read_board(pcb)
    except Exception as exc:
        return _internal(exc)
    print(f"Scanned {result.model.name}: {len(result.flags)} task(s) for a person, see {report}")
    return _to_schematic(board, args)


def _calibrate(argv: Sequence[str]) -> int:
    args = _calibrate_parser().parse_args(argv)
    _logging(args.verbose)
    try:
        cal = calibrate(args.backlit, model_from_pcbdoc(args.board), args.scanner, args.dpi)
        save_calibration(args.calibration, cal)
    except (BoardError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{cal.scanner}: scale x {cal.scale_x:.5f}, y {cal.scale_y:.5f} -> {args.calibration}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns 0 ok, 1 check failed, 2 bad input, 3 internal error."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list[:1] == ["scan"]:
        return _scan(args_list[1:])
    if args_list[:1] == ["calibrate"]:
        return _calibrate(args_list[1:])
    args = _build_parser().parse_args(args_list)
    _logging(args.verbose)
    try:
        board = read_board(args.board)
    except (BoardError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return _to_schematic(board, args)


if __name__ == "__main__":
    raise SystemExit(main())
