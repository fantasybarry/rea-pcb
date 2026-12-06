"""Symbol library loading and evidence-based symbol selection."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from altium_monkey import AltiumSchDoc, AltiumSchLib

from rea_pcb.model import CONNECTOR_PREFIXES, Part, is_damaged_comment, ref_prefix

logger = logging.getLogger(__name__)

_NON_ALNUM_RE = re.compile(r"[^A-Za-z0-9]")
_GENERIC_MAP: dict[str, str] = {"R": "Res", "C": "Cap", "D": "D"}
UNMEASURED = "unmeasured"  # value of an unmarked part nobody measured (scan step)


class Level(StrEnum):
    """Confidence level of an automated decision."""

    PROVEN = "proven"
    STRONG = "strong"
    LIKELY = "likely"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Symbol:
    """Metadata for a schematic symbol in an Altium .SchLib file."""

    name: str
    library: Path
    units: int
    pins: Mapping[str, str]


@dataclass(frozen=True)
class Choice:
    """Symbol choice for a single PCB component along with evidence."""

    ref: str
    symbol: Symbol | None
    level: Level
    reason: str
    candidates: tuple[str, ...]


def normalise(text: str) -> str:
    """Return upper-case ASCII letters and digits only."""
    return _NON_ALNUM_RE.sub("", text.upper())


def _first_word_norm(comment: str) -> str:
    parts = comment.strip().split()
    return normalise(parts[0]) if parts else ""


def mapping_key(part: Part) -> str | None:
    """Build saved-mapping key 'footprint|normalised first word', or None if damaged/empty."""
    if not part.comment.strip() or is_damaged_comment(part.comment):
        return None
    if part.comment.strip().lower() == UNMEASURED:
        return None
    word = _first_word_norm(part.comment)
    if not word:
        return None
    return f"{part.footprint}|{word}"


def _read_schlib(lib_path: Path) -> list[Symbol]:
    schlib = AltiumSchLib(str(lib_path))
    result: list[Symbol] = []
    for sym in schlib.symbols:
        pins: dict[str, str] = {}
        max_part = 1
        for pin in sym.pins:
            desig = str(pin.designator).strip()
            pname = str(pin.name).strip()
            pins[desig] = pname
            if getattr(pin, "owner_part_id", 0) > max_part:
                max_part = int(pin.owner_part_id)
        units = max(1, int(getattr(sym, "part_count", 1) or 1), max_part)
        result.append(Symbol(name=str(sym.name), library=lib_path, units=units, pins=pins))
    return result


def load_symbols(
    libs: Sequence[Path],
    schdocs: Sequence[Path],
    work: Path,
) -> tuple[Symbol, ...]:
    """Load symbols from .SchLib files first, then extracted from reference .SchDoc files."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    loaded: list[Symbol] = []

    def _add_from(lib_path: Path) -> None:
        for sym in _read_schlib(lib_path):
            if sym.name not in seen:
                seen.add(sym.name)
                loaded.append(sym)

    for lib_path in libs:
        _add_from(Path(lib_path))

    for idx, sch_path in enumerate(schdocs):
        doc = AltiumSchDoc(str(sch_path))
        extracted = doc.extract_schlib()
        out_lib = work / f"ref_{idx}_{Path(sch_path).stem}.SchLib"
        extracted.save(str(out_lib))
        _add_from(out_lib)

    logger.debug("Loaded %d unique symbols", len(loaded))
    return tuple(loaded)


def _shared_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def choose(
    part: Part,
    symbols: Sequence[Symbol],
    saved: Mapping[str, str],
) -> Choice:
    """Choose the best schematic symbol for part using ordered evidence rules."""
    pad_set = set(part.pads)
    eligible = [s for s in symbols if set(s.pins) == pad_set]
    if not eligible:
        return Choice(
            ref=part.ref,
            symbol=None,
            level=Level.UNKNOWN,
            reason="No symbol matches pad set",
            candidates=(),
        )

    # Rule 1: Saved mapping choice.
    key = mapping_key(part)
    if key is not None and key in saved:
        wanted = saved[key]
        wanted_norm = normalise(wanted)
        saved_matches = [
            s for s in eligible if s.name == wanted or normalise(s.name) == wanted_norm
        ]
        if saved_matches:
            pick = saved_matches[0]
            return Choice(
                ref=part.ref,
                symbol=pick,
                level=Level.STRONG,
                reason=f"Matched saved choice for {key}",
                candidates=(pick.name,),
            )

    # Rule 2: PCB source_symbol exact match after normalise.
    if part.source_symbol:
        src_norm = normalise(part.source_symbol)
        src_matches = [s for s in eligible if normalise(s.name) == src_norm]
        if src_matches:
            pick = src_matches[0]
            return Choice(
                ref=part.ref,
                symbol=pick,
                level=Level.STRONG,
                reason=f"Matched PCB source symbol {part.source_symbol}",
                candidates=tuple(s.name for s in src_matches),
            )

    prefix = ref_prefix(part.ref)
    is_generic_prefix = prefix in _GENERIC_MAP or prefix in CONNECTOR_PREFIXES

    # Rule 3: Damaged non-generic parts stay Unknown.
    if is_damaged_comment(part.comment) and not is_generic_prefix:
        return Choice(
            ref=part.ref,
            symbol=None,
            level=Level.UNKNOWN,
            reason="Damaged part requires manual selection",
            candidates=tuple(s.name for s in eligible),
        )

    # Rule 4: Generic passive / diode / connector rules by designator prefix.
    if prefix in _GENERIC_MAP:
        target_name = _GENERIC_MAP[prefix]
        gen_matches = [s for s in eligible if s.name == target_name]
        if gen_matches:
            lvl = Level.STRONG if len(gen_matches) == 1 else Level.LIKELY
            return Choice(
                ref=part.ref,
                symbol=gen_matches[0],
                level=lvl,
                reason=f"Generic {prefix} symbol {gen_matches[0].name}",
                candidates=tuple(s.name for s in gen_matches),
            )
    elif prefix in CONNECTOR_PREFIXES:
        conn_matches = [s for s in eligible if s.name.startswith("CN_")]
        if conn_matches:
            lvl = Level.STRONG if len(conn_matches) == 1 else Level.LIKELY
            return Choice(
                ref=part.ref,
                symbol=conn_matches[0],
                level=lvl,
                reason=f"Connector symbol {conn_matches[0].name}",
                candidates=tuple(s.name for s in conn_matches),
            )

    # Rule 5: First word of comment equals symbol name after normalise.
    first_word = _first_word_norm(part.comment)
    if first_word:
        exact_matches = [s for s in eligible if normalise(s.name) == first_word]
        if len(exact_matches) == 1:
            return Choice(
                ref=part.ref,
                symbol=exact_matches[0],
                level=Level.STRONG,
                reason=f"Exact part-number match {exact_matches[0].name}",
                candidates=(exact_matches[0].name,),
            )
        if len(exact_matches) > 1:
            return Choice(
                ref=part.ref,
                symbol=exact_matches[0],
                level=Level.LIKELY,
                reason=f"Multiple exact matches for {first_word}",
                candidates=tuple(s.name for s in exact_matches),
            )

        # Rule 6: Shared prefix of at least 6 characters (longest prefix).
        scored = [(_shared_prefix_len(first_word, normalise(s.name)), s) for s in eligible]
        near = [(n, s) for n, s in scored if n >= 6]
        if near:
            best_len = max(n for n, _ in near)
            best_syms = [s for n, s in near if n == best_len]
            return Choice(
                ref=part.ref,
                symbol=best_syms[0],
                level=Level.LIKELY,
                reason=f"Near part-number match {best_syms[0].name} ({best_len}-char prefix)",
                candidates=tuple(s.name for s in best_syms),
            )

    # Rule 7: Otherwise Unknown.
    return Choice(
        ref=part.ref,
        symbol=None,
        level=Level.UNKNOWN,
        reason="No matching symbol found",
        candidates=tuple(s.name for s in eligible),
    )


def apply_answer(
    part: Part,
    base: Choice,
    symbols: Sequence[Symbol],
    answer: str | None,
) -> Choice:
    """Override a base Choice with a user-supplied symbol name if valid for part's pads."""
    wanted = (answer or "").strip()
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
