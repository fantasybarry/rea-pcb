"""End-to-end schematic generation pipeline with independent verification gate."""

from __future__ import annotations

import logging
import re
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from rea_pcb.checks import check_board_coverage, check_drawing, check_netlist, check_sheet_drawing
from rea_pcb.copper import find_groups
from rea_pcb.findings import find_findings
from rea_pcb.layout import LayoutConfig, place_sheets
from rea_pcb.model import Board, Part
from rea_pcb.names import name_nets
from rea_pcb.report import Answers, Report, build_report, write_report
from rea_pcb.routing import route
from rea_pcb.sch_reader import read_sch
from rea_pcb.sch_writer import render_svg, write
from rea_pcb.symbols import Choice, Level, Symbol, choose, normalise

logger = logging.getLogger(__name__)

_MULTI_SHEET_NOTE = (
    "Board split across multiple sheets; open all sheets in one Altium project "
    "with global net identifier scope."
)


def _remove_previous_output(out: Path, name: str) -> None:
    """Delete an earlier run's <name>.SchDoc/.svg and <name>_<n> sheets, nothing else."""
    own = re.compile(rf"{re.escape(name)}(_\d+)?\.(SchDoc|svg)")
    for f in out.iterdir():
        if f.is_file() and own.fullmatch(f.name):
            f.unlink()


def _apply_symbol_answer(
    part: Part,
    base: Choice,
    symbols: Sequence[Symbol],
    answers: Answers,
) -> Choice:
    if part.ref not in answers.symbols:
        return base
    wanted = answers.symbols[part.ref].strip()
    if not wanted:
        return base
    pad_set = set(part.pads)
    eligible = [s for s in symbols if set(s.pins) == pad_set]
    wanted_norm = normalise(wanted)
    matches = [s for s in eligible if s.name == wanted or normalise(s.name) == wanted_norm]
    if not matches:
        return Choice(
            ref=part.ref,
            symbol=None,
            level=Level.UNKNOWN,
            reason=f"Answered symbol '{wanted}' not found with matching pad set",
            candidates=tuple(s.name for s in eligible),
        )
    pick = matches[0]
    return Choice(
        ref=part.ref,
        symbol=pick,
        level=Level.STRONG,
        reason=f"User answer ({pick.name})",
        candidates=(pick.name,),
    )


def resolve_choices(
    board: Board,
    symbols: Sequence[Symbol],
    saved: Mapping[str, str],
    answers: Answers,
) -> dict[str, Choice]:
    """Select symbols for all parts on board, applying any user answers."""
    return {
        part.ref: _apply_symbol_answer(part, choose(part, symbols, saved), symbols, answers)
        for part in board.parts
    }


def generate(
    board: Board,
    symbols: Sequence[Symbol],
    saved: Mapping[str, str],
    answers: Answers,
    out: Path,
    cfg: LayoutConfig,
) -> Report:
    """Run the full pipeline; write .SchDoc and .svg to out only after checks pass."""
    t0 = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    groups = find_groups(board)
    choices = resolve_choices(board, symbols, saved, answers)
    net_names = name_nets(board, groups, choices, answers.nets)
    findings = find_findings(board, groups)
    sheets = place_sheets(board, groups, choices, net_names, answers.moves, cfg)
    drawings = [route(sheet_parts, groups, net_names, cfg) for sheet_parts in sheets]

    multi = len(drawings) > 1
    notes: tuple[str, ...] = (_MULTI_SHEET_NOTE,) if multi else ()

    with tempfile.TemporaryDirectory(prefix="rea_pcb_") as tmp:
        tmp_dir = Path(tmp)
        stems = (
            [f"{board.name}_{i}" for i in range(1, len(drawings) + 1)]
            if multi
            else [board.name]
        )
        tmp_schs = [tmp_dir / f"{stem}.SchDoc" for stem in stems]
        for drawing, sch_path in zip(drawings, tmp_schs, strict=True):
            write(drawing, sch_path)

        combined_view = read_sch(tmp_schs)
        errors: list[str] = list(check_netlist(groups, combined_view))
        if not multi:
            errors.extend(check_drawing(board, combined_view, drawings[0], cfg))
        else:
            errors.extend(check_board_coverage(board, combined_view))
            for sch_path, drawing in zip(tmp_schs, drawings, strict=True):
                errors.extend(check_sheet_drawing(read_sch([sch_path]), drawing, cfg))

        _remove_previous_output(out, board.name)
        if not errors:
            for stem, sch_path in zip(stems, tmp_schs, strict=True):
                svg_text = render_svg(sch_path)
                tmp_svg = tmp_dir / f"{stem}.svg"
                tmp_svg.write_text(svg_text, encoding="utf-8")
                shutil.move(str(sch_path), str(out / sch_path.name))
                shutil.move(str(tmp_svg), str(out / tmp_svg.name))
            logger.info("Generated %d sheet(s) for %s in %s", len(stems), board.name, out)
        else:
            logger.error(
                "Verification gate failed with %d error(s); no .SchDoc written", len(errors)
            )

    elapsed = time.perf_counter() - t0
    report = build_report(choices, net_names, findings, errors, elapsed, notes=notes)
    write_report(report, out / "report.json")
    return report
