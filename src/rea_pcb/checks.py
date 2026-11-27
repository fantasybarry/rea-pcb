"""Netlist gate and schematic drawing verification checks."""

from __future__ import annotations

import logging
from collections.abc import Iterable

from rea_pcb.geometry import Rect, boxes_overlap, label_text_box, port_text_box
from rea_pcb.layout import LayoutConfig, full_box, text_box
from rea_pcb.model import Board, Groups, PadKey
from rea_pcb.sch_reader import SchView
from rea_pcb.sch_writer import Drawing, bounds

logger = logging.getLogger(__name__)


def _fmt_pads(pads: Iterable[PadKey]) -> str:
    return ", ".join(sorted(f"{ref}.{pin}" for ref, pin in pads))


def check_netlist(expected: Groups, view: SchView) -> tuple[str, ...]:
    """Compare expected copper pad groups against the independently read schematic netlist."""
    if expected == view.groups:
        return ()

    errors: list[str] = []
    exp_pads: set[PadKey] = {pad for grp in expected for pad in grp}
    got_pads: set[PadKey] = {pad for grp in view.groups for pad in grp}

    missing = exp_pads - got_pads
    if missing:
        errors.append(f"Missing pads in schematic netlist: {_fmt_pads(missing)}")

    extra = got_pads - exp_pads
    if extra:
        errors.append(f"Unexpected pads in schematic netlist: {_fmt_pads(extra)}")

    got_by_pad: dict[PadKey, frozenset[PadKey]] = {
        pad: grp for grp in view.groups for pad in grp
    }

    for exp_grp in sorted(expected, key=lambda g: sorted(g)):
        if exp_grp in view.groups:
            continue
        actual_groups = {got_by_pad[p] for p in exp_grp if p in got_by_pad}
        if len(actual_groups) > 1:
            errors.append(
                f"Expected net ({_fmt_pads(exp_grp)}) was split across "
                f"{len(actual_groups)} schematic nets"
            )
        elif len(actual_groups) == 1:
            actual = next(iter(actual_groups))
            extra_in_net = actual - exp_grp
            missing_in_net = exp_grp - actual
            details: list[str] = []
            if extra_in_net:
                details.append(f"shorted with {_fmt_pads(extra_in_net)}")
            if missing_in_net:
                details.append(f"missing {_fmt_pads(missing_in_net)}")
            errors.append(f"Net mismatch for ({_fmt_pads(exp_grp)}): {'; '.join(details)}")

    return tuple(errors)


def check_sheet_drawing(
    view: SchView,
    drawing: Drawing,
    cfg: LayoutConfig,
) -> tuple[str, ...]:
    """Check geometric and structural invariants of a single schematic sheet."""
    errors: list[str] = []

    for pin in view.pins:
        if pin.hidden:
            errors.append(f"Hidden pin {pin.key[0]}.{pin.key[1]} must be visible")

    for rp in view.parts:
        if rp.part_count < 2:
            errors.append(
                f"Invalid PartCount={rp.part_count} on {rp.ref} (Altium requires >= 2)"
            )

    sheet_w, sheet_h = cfg.sheet
    for part in drawing.parts:
        x1, y1, x2, y2 = full_box(part, cfg)
        if x1 < 0 or y1 < 0 or x2 > sheet_w or y2 > sheet_h:
            errors.append(
                f"Part {part.ref} (unit {part.unit}) lies outside sheet "
                f"bounds (0..{sheet_w}, 0..{sheet_h}): {(x1, y1, x2, y2)}"
            )

    body_boxes = [bounds(p) for p in drawing.parts]
    text_boxes = [text_box(p, cfg) for p in drawing.parts]
    n = len(drawing.parts)
    for i in range(n):
        pi = drawing.parts[i]
        for j in range(i + 1, n):
            pj = drawing.parts[j]
            if boxes_overlap(body_boxes[i], body_boxes[j]):
                errors.append(f"Overlapping symbols: {pi.ref} and {pj.ref}")
            if boxes_overlap(text_boxes[i], text_boxes[j]):
                errors.append(f"Overlapping text: {pi.ref} and {pj.ref}")
            elif boxes_overlap(body_boxes[i], text_boxes[j]) or boxes_overlap(
                text_boxes[i], body_boxes[j]
            ):
                errors.append(f"Text overlaps symbol: {pi.ref} and {pj.ref}")

    # Check power port and net label text boxes against component texts and each other.
    net_texts: list[tuple[str, Rect]] = [
        (f"port {text}@({x},{y})", port_text_box((x, y), text, rot))
        for text, x, y, rot in drawing.ports
    ] + [
        (f"label {text}@({x},{y})", label_text_box((x, y), text, rot))
        for text, x, y, rot in drawing.labels
    ]
    for label_id, nbox in net_texts:
        for pi, tbox, bbox in zip(drawing.parts, text_boxes, body_boxes, strict=True):
            if boxes_overlap(nbox, tbox):
                errors.append(f"Overlapping text: {label_id} and {pi.ref}")
            if boxes_overlap(nbox, bbox):
                errors.append(f"Net text over symbol: {label_id} and {pi.ref}")
    for i in range(len(net_texts)):
        id_a, box_a = net_texts[i]
        for j in range(i + 1, len(net_texts)):
            id_b, box_b = net_texts[j]
            if boxes_overlap(box_a, box_b):
                errors.append(f"Overlapping net text: {id_a} and {id_b}")

    return tuple(errors)


def check_board_coverage(board: Board, view: SchView) -> tuple[str, ...]:
    """Verify every board part and pin appears in the schematic view."""
    errors: list[str] = []
    board_refs = {p.ref for p in board.parts}
    view_refs = {p.ref for p in view.parts}
    for ref in sorted(board_refs - view_refs):
        errors.append(f"Missing part {ref} in schematic")

    board_pins: set[PadKey] = {(p.ref, pad) for p in board.parts for pad in p.pads}
    view_pins: set[PadKey] = {pin.key for pin in view.pins}
    for ref, pad in sorted(board_pins - view_pins):
        errors.append(f"Missing pin {ref}.{pad} in schematic")
    return tuple(errors)


def check_drawing(
    board: Board,
    view: SchView,
    drawing: Drawing,
    cfg: LayoutConfig,
) -> tuple[str, ...]:
    """Verify part/pin completeness, visibility, PartCount, bounds, and overlaps."""
    errors = [*check_board_coverage(board, view), *check_sheet_drawing(view, drawing, cfg)]
    if errors:
        logger.warning("Drawing checks found %d issue(s) on %s", len(errors), board.name)
    return tuple(errors)
