"""Command-line interface for rea-pcb."""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from rea_pcb.board import read_board
from rea_pcb.layout import LayoutConfig
from rea_pcb.model import BoardError
from rea_pcb.pipeline import generate, resolve_choices
from rea_pcb.report import load_answers, load_mapping, save_mapping
from rea_pcb.symbols import load_symbols

logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rea-pcb",
        description="Turn a redrawn Altium .PcbDoc into a netlist-exact .SchDoc.",
    )
    parser.add_argument("board", type=Path, help="Input .PcbDoc file (opened read-only)")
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
        "--mapping",
        type=Path,
        default=None,
        help="Saved footprint+value symbol mapping JSON file",
    )
    parser.add_argument(
        "--answers",
        type=Path,
        default=None,
        help="User answers JSON file (symbols, nets, moves)",
    )
    parser.add_argument(
        "-o",
        "--out",
        required=True,
        type=Path,
        help="Output directory for .SchDoc, .svg, and report.json",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns 0 ok, 1 check failed, 2 bad input, 3 internal error."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    try:
        board = read_board(args.board)
        saved = load_mapping(args.mapping)
        answers = load_answers(args.answers)
    except (BoardError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="rea_pcb_syms_") as sym_work:
        try:
            symbols = load_symbols(args.libs, args.ref_schs, Path(sym_work))
        except Exception as exc:
            print(f"error: failed to load symbol libraries: {exc}", file=sys.stderr)
            return 2

        cfg = LayoutConfig()
        try:
            report = generate(board, symbols, saved, answers, args.out, cfg)
        except Exception as exc:  # anything here is our bug, not bad input
            logger.debug("generate failed", exc_info=True)
            print(f"error: internal error, please report: {exc!r}", file=sys.stderr)
            return 3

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


if __name__ == "__main__":
    raise SystemExit(main())
