"""Answers input, JSON report data structures, and mapping persistence."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rea_pcb.findings import Finding
from rea_pcb.model import Board
from rea_pcb.names import NetName
from rea_pcb.symbols import Choice, Level, mapping_key

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Answers:
    """User-provided overrides for symbol choices, net names, and block moves."""

    symbols: Mapping[str, str] = field(default_factory=dict)
    nets: Mapping[str, str] = field(default_factory=dict)
    moves: Mapping[str, tuple[int, int]] = field(default_factory=dict)


@dataclass(frozen=True)
class Report:
    """Structured run report written to report.json."""

    decisions: tuple[dict[str, Any], ...]
    nets: tuple[dict[str, Any], ...]
    warnings: tuple[dict[str, Any], ...]
    questions: tuple[dict[str, Any], ...]
    checks: tuple[str, ...]
    seconds: float
    altium_verified: bool
    ok: bool
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "decisions": list(self.decisions),
            "nets": list(self.nets),
            "warnings": list(self.warnings),
            "questions": list(self.questions),
            "checks": list(self.checks),
            "seconds": round(self.seconds, 4),
            "altium_verified": self.altium_verified,
        }
        if self.notes:
            payload["notes"] = list(self.notes)
        return payload


def load_answers(path: Path | None) -> Answers:
    """Load an Answers JSON file, or return empty Answers if path is None."""
    if path is None:
        return Answers()
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: answers file must be a JSON object")

    raw_syms = raw.get("symbols", {})
    raw_nets = raw.get("nets", {})
    raw_moves = raw.get("moves", {})
    if (
        not isinstance(raw_syms, dict)
        or not isinstance(raw_nets, dict)
        or not isinstance(raw_moves, dict)
    ):
        raise ValueError(f"{path}: symbols, nets, and moves must be JSON objects")

    moves: dict[str, tuple[int, int]] = {}
    for ref, delta in raw_moves.items():
        if not isinstance(delta, list) or len(delta) != 2:
            raise ValueError(f"{path}: move for {ref} must be [dx, dy]")
        moves[str(ref)] = (int(delta[0]), int(delta[1]))

    return Answers(
        symbols={str(k): str(v) for k, v in raw_syms.items()},
        nets={str(k): str(v) for k, v in raw_nets.items()},
        moves=moves,
    )


def load_mapping(path: Path | None) -> dict[str, str]:
    """Load saved footprint|value -> symbol mappings, or empty dict if absent."""
    if path is None or not Path(path).exists():
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: mapping file must be a JSON object")
    return {str(k): str(v) for k, v in raw.items()}


def save_mapping(
    path: Path,
    existing: Mapping[str, str],
    board: Board,
    choices: Mapping[str, Choice],
    answers: Answers,
) -> dict[str, str]:
    """Persist confirmed symbol answers for non-damaged parts to the mapping JSON file."""
    updated = dict(existing)
    for part in board.parts:
        if part.ref not in answers.symbols:
            continue
        choice = choices.get(part.ref)
        if choice is None or choice.symbol is None:
            continue
        key = mapping_key(part)
        if key is None:
            continue
        updated[key] = choice.symbol.name

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(updated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.debug("Saved %d mapping entries to %s", len(updated), path)
    return updated


def build_report(
    choices: Mapping[str, Choice],
    net_names: Sequence[NetName],
    findings: Sequence[Finding],
    checks: Sequence[str],
    seconds: float,
    notes: Sequence[str] = (),
) -> Report:
    """Assemble a Report from pipeline outputs."""
    decisions: list[dict[str, Any]] = []
    questions: list[dict[str, Any]] = []

    for ref in sorted(choices):
        ch = choices[ref]
        sym_name = ch.symbol.name if ch.symbol is not None else None
        decisions.append(
            {
                "ref": ch.ref,
                "symbol": sym_name,
                "level": ch.level.value,
                "reason": ch.reason,
                "candidates": list(ch.candidates),
            }
        )
        if ch.level in (Level.LIKELY, Level.UNKNOWN):
            questions.append(
                {
                    "kind": "symbol",
                    "ref": ch.ref,
                    "level": ch.level.value,
                    "suggested": sym_name,
                    "candidates": list(ch.candidates),
                    "reason": ch.reason,
                }
            )

    nets_list: list[dict[str, Any]] = []
    for nn in net_names:
        sorted_pads = sorted(f"{r}.{p}" for r, p in nn.group)
        nets_list.append(
            {
                "name": nn.name,
                "level": nn.level.value,
                "reason": nn.reason,
                "pads": sorted_pads,
            }
        )
        if nn.level in (Level.LIKELY, Level.UNKNOWN):
            questions.append(
                {
                    "kind": "net",
                    "name": nn.name,
                    "pad": sorted_pads[0] if sorted_pads else "",
                    "level": nn.level.value,
                    "reason": nn.reason,
                    "pads": sorted_pads,
                }
            )

    warnings_list = [
        {"kind": f.kind, "refs": list(f.refs), "text": f.text} for f in findings
    ]
    checks_tuple = tuple(checks)
    return Report(
        decisions=tuple(decisions),
        nets=tuple(nets_list),
        warnings=tuple(warnings_list),
        questions=tuple(questions),
        checks=checks_tuple,
        seconds=seconds,
        altium_verified=False,
        ok=len(checks_tuple) == 0,
        notes=tuple(notes),
    )


def write_report(report: Report, path: Path) -> None:
    """Write report JSON to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
