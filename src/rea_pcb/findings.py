"""Detect suspicious PCB/netlist findings that warn without blocking export."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from rea_pcb.copper import declared_groups, split_pads
from rea_pcb.model import Board, Groups, PadKey, Part

logger = logging.getLogger(__name__)

_PREFIX_RE = re.compile(r"^[A-Za-z]+")
_CODE_RE = re.compile(r"\((\d{3})[A-Za-z]?\)")
_RES_VAL_RE = re.compile(r"(?i)(?:^|\s)(\d+(?:\.\d+)?)\s*(G|M|K|R|Ω|OHM)?(?:\s|$)")
_RES_EURO_RE = re.compile(r"(?i)(?:^|\s)(\d+)(R|K|M)(\d+)(?:\s|$)")
_CAP_VAL_RE = re.compile(r"(?i)(?:^|\s)(\d+(?:\.\d+)?)\s*(p|n|u|µ|μ|m)F?(?:\s|$)")

_RES_MULT: dict[str, float] = {
    "": 1.0,
    "R": 1.0,
    "Ω": 1.0,
    "OHM": 1.0,
    "K": 1e3,
    "M": 1e6,
    "G": 1e9,
}
_CAP_MULT_PF: dict[str, float] = {
    "P": 1.0,
    "N": 1e3,
    "U": 1e6,
    "µ": 1e6,
    "Μ": 1e6,
    "M": 1e9,
}


@dataclass(frozen=True)
class Finding:
    """A non-blocking warning about a suspicious board or netlist condition."""

    kind: str
    refs: tuple[str, ...]
    text: str


def _ref_prefix(ref: str) -> str:
    m = _PREFIX_RE.match(ref.strip())
    return m.group(0).upper() if m else ""


def _parse_res_ohms(comment: str) -> float | None:
    euro = _RES_EURO_RE.search(comment)
    if euro:
        whole, unit, frac = euro.groups()
        val = float(f"{whole}.{frac}")
        return val * _RES_MULT[unit.upper()]
    m = _RES_VAL_RE.search(comment)
    if not m:
        return None
    val = float(m.group(1))
    unit = (m.group(2) or "").upper()
    return val * _RES_MULT.get(unit, 1.0)


def _parse_cap_pf(comment: str) -> float | None:
    m = _CAP_VAL_RE.search(comment)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).upper()
    return val * _CAP_MULT_PF[unit]


def _check_value_code(part: Part) -> Finding | None:
    prefix = _ref_prefix(part.ref)
    if prefix not in {"R", "C"}:
        return None
    code_match = _CODE_RE.search(part.comment)
    if not code_match:
        return None
    digits = code_match.group(1)
    code_val = float(int(digits[:2]) * (10 ** int(digits[2])))
    parsed = _parse_res_ohms(part.comment) if prefix == "R" else _parse_cap_pf(part.comment)
    if parsed is None or max(parsed, code_val) == 0.0:
        return None
    rel_err = abs(parsed - code_val) / max(parsed, code_val)
    if rel_err > 0.01:
        unit_label = "ohm" if prefix == "R" else "pF"
        return Finding(
            kind="value_code",
            refs=(part.ref,),
            text=(
                f"{part.ref}: comment '{part.comment}' value ({parsed:g} {unit_label}) "
                f"disagrees with code ({digits} = {code_val:g} {unit_label})"
            ),
        )
    return None


def find_findings(board: Board, groups: Groups) -> tuple[Finding, ...]:
    """Scan board and copper groups for suspicious conditions."""
    findings: list[Finding] = []
    pad_to_group: dict[PadKey, frozenset[PadKey]] = {}
    for grp in groups:
        for pad in grp:
            pad_to_group[pad] = grp

    for part in sorted(board.parts, key=lambda p: p.ref):
        comment = part.comment.strip()
        if not comment:
            findings.append(
                Finding(kind="missing_value", refs=(part.ref,), text=f"{part.ref}: missing comment")
            )
        elif comment.startswith("破损"):
            findings.append(
                Finding(
                    kind="damaged",
                    refs=(part.ref,),
                    text=f"{part.ref}: damaged part ({comment})",
                )
            )

        if len(part.pads) == 2:
            g0 = pad_to_group.get((part.ref, part.pads[0]))
            g1 = pad_to_group.get((part.ref, part.pads[1]))
            if g0 is not None and g0 == g1:
                findings.append(
                    Finding(
                        kind="both_pins_one_net",
                        refs=(part.ref,),
                        text=f"{part.ref}: both pins are on the same net",
                    )
                )

        vc = _check_value_code(part)
        if vc is not None:
            findings.append(vc)

    for grp in sorted((g for g in groups if len(g) == 1), key=lambda g: next(iter(g))):
        ref, pin_num = next(iter(grp))
        findings.append(
            Finding(
                kind="single_pin",
                refs=(ref,),
                text=f"{ref}.{pin_num}: unconnected pin",
            )
        )

    for ref, pin_num in sorted(split_pads(board)):
        findings.append(
            Finding(
                kind="split_pad",
                refs=(ref,),
                text=(
                    f"{ref}.{pin_num}: multiple pads share this number "
                    "but are not joined by copper"
                ),
            )
        )

    has_declared_nets = any(c.pad is not None and c.net is not None for c in board.copper)
    if has_declared_nets:
        decl = declared_groups(board)
        if groups != decl:
            decl_map: dict[PadKey, frozenset[PadKey]] = {
                pad: grp for grp in decl for pad in grp
            }
            diff_refs = sorted(
                {
                    pad[0]
                    for pad, grp in pad_to_group.items()
                    if decl_map.get(pad) != grp
                }
            )
            findings.append(
                Finding(
                    kind="copper_differs",
                    refs=tuple(diff_refs),
                    text=(
                        f"Copper connectivity differs from PCB pad nets on "
                        f"{', '.join(diff_refs)}"
                    ),
                )
            )

    logger.debug("Found %d findings on %s", len(findings), board.name)
    return tuple(findings)
