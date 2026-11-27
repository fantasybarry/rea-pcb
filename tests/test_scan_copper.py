"""Tests for scan/copper_img.py: copper per side, with what the image cannot decide."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from altium_monkey import AltiumPcbDoc
from shapely import union_all
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry
from synth import Plant, SynthConfig, calibration_for, frame_model, render_scans, to_frame

from rea_pcb.copper import find_groups
from rea_pcb.model import Groups, PadKey
from rea_pcb.pcb_model import PcbModel, Side, board_from_model, pad_polygon
from rea_pcb.scan.align import Aligned, align
from rea_pcb.scan.copper_img import CopperResult, find_copper
from rea_pcb.scan.scan_io import load_scans


def _groups(frame: PcbModel, copper: dict[Side, BaseGeometry]) -> Groups:
    return find_groups(board_from_model(replace(frame, copper=copper)))


def _refines(got: Groups, truth: Groups) -> bool:
    """Every group of got lies inside one true net: nothing wrongly joined (splits allowed)."""
    return all(any(g <= t for t in truth) for g in got)


def _optimistic(cu: CopperResult) -> dict[Side, BaseGeometry]:
    return {s: union_all([cu.copper[s], cu.uncertain[s]]) for s in cu.copper}


def _pessimistic(cu: CopperResult) -> dict[Side, BaseGeometry]:
    return {s: cu.copper[s].difference(cu.uncertain[s]) for s in cu.copper}


def _scan(model: PcbModel, tmp: Path, cfg: SynthConfig) -> tuple[Aligned, PcbModel]:
    folder = render_scans(model, tmp, cfg)
    return align(load_scans(folder), calibration_for(cfg)), frame_model(model, folder)


def test_synthetic_copper_gives_the_true_netlist(
    hl_model: PcbModel, hl_aligned: Aligned, hl_scans: Path
) -> None:
    truth = find_groups(board_from_model(hl_model))
    frame = frame_model(hl_model, hl_scans)
    cu = find_copper(hl_aligned)
    assert cu.rescan == ()
    assert _groups(frame, _optimistic(cu)) == truth
    assert _refines(_groups(frame, _pessimistic(cu)), truth)


def _long_top_track(pcb: Path, model: PcbModel) -> tuple[float, float]:
    pads = union_all([pad_polygon(p) for q in model.parts for p in q.pads]).buffer(80)
    for t in AltiumPcbDoc.from_file(str(pcb)).tracks:
        x1, y1, x2, y2 = (v / 10000 for v in (t.start_x, t.start_y, t.end_x, t.end_y))
        mid = Point((x1 + x2) / 2, (y1 + y2) / 2)
        if t.layer == 1 and abs(y1 - y2) < 1 and abs(x1 - x2) > 250 and not pads.contains(mid):
            return mid.x, mid.y
    raise AssertionError("no long horizontal top track")


def test_silkscreen_over_a_trace_does_not_cut_it(
    HL_PCB: Path, hl_model: PcbModel, tmp_path: Path
) -> None:
    mx, my = _long_top_track(HL_PCB, hl_model)
    plant = Plant("silk", "top", ((mx - 40, my + 20),), text="AB8")
    a, frame = _scan(hl_model, tmp_path, SynthConfig(plants=(plant,)))
    cu = find_copper(a)
    truth = find_groups(board_from_model(hl_model))
    assert _groups(frame, _optimistic(cu)) == truth
    assert _refines(_groups(frame, _pessimistic(cu)), truth)  # never joins what is apart
    centre = Point(*to_frame(tmp_path, mx, my))
    assert cu.copper["top"].contains(centre)


def _close_pads_of_two_nets(model: PcbModel) -> tuple[PadKey, PadKey, LineString]:
    truth = find_groups(board_from_model(model))
    group_of = {k: g for g in truth for k in g}
    pads = [(q.ref, p) for q in model.parts for p in q.pads if p.side == "top"]
    blockers = union_all(
        [model.copper["top"], *(Point(v.x, v.y).buffer(v.diameter / 2) for v in model.vias)]
    )
    for i, (ra, pa) in enumerate(pads):
        for rb, pb in pads[i + 1 :]:
            ka, kb = (ra, pa.number), (rb, pb.number)
            if group_of[ka] == group_of[kb]:
                continue
            seg = LineString([(pa.x, pa.y), (pb.x, pb.y)])
            if not 40 < seg.length < 150:
                continue
            others = union_all([pad_polygon(p) for _, p in pads if p not in (pa, pb)])
            gap = seg.difference(pad_polygon(pa).union(pad_polygon(pb)))
            if not gap.buffer(12).intersects(union_all([blockers, others])):
                return ka, kb, seg
    raise AssertionError("no free gap between pads of two nets")


def test_faint_trace_is_uncertain(hl_model: PcbModel, tmp_path: Path) -> None:
    ka, kb, seg = _close_pads_of_two_nets(hl_model)
    plant = Plant("faint", "top", tuple(seg.coords), width=10)
    a, frame = _scan(hl_model, tmp_path, SynthConfig(plants=(plant,)))
    cu = find_copper(a)
    truth = find_groups(board_from_model(hl_model))
    assert _refines(_groups(frame, _pessimistic(cu)), truth)
    joined = next(g for g in _groups(frame, _optimistic(cu)) if ka in g)
    assert kb in joined


def test_gold_pads_are_copper(hl_model: PcbModel, tmp_path: Path) -> None:
    a, frame = _scan(hl_model, tmp_path, SynthConfig(finish="enig"))
    cu = find_copper(a)
    assert _groups(frame, _optimistic(cu)) == find_groups(board_from_model(hl_model))


@pytest.mark.parametrize("mask", ["black"])
def test_black_mask_asks_for_rescan(hl_model: PcbModel, tmp_path: Path, mask: str) -> None:
    a, _ = _scan(hl_model, tmp_path, SynthConfig(mask=mask))  # type: ignore[arg-type]
    assert find_copper(a).rescan == ("top", "bottom")


def test_silkscreen_across_a_gap_never_bridges_it(hl_model: PcbModel, tmp_path: Path) -> None:
    ka, kb, seg = _close_pads_of_two_nets(hl_model)
    mid = seg.interpolate(0.5, normalized=True)
    plant = Plant("silk", "top", ((mid.x - 30, mid.y + 15),), text="H11")
    a, frame = _scan(hl_model, tmp_path, SynthConfig(plants=(plant,)))
    cu = find_copper(a)
    joined = next(g for g in _groups(frame, _optimistic(cu)) if ka in g)
    assert kb not in joined


def test_silkscreen_along_a_gap_is_unclear_not_copper() -> None:
    """A stroke lying along the gap between two traces, over both edges, must not join them."""
    import numpy as np

    from rea_pcb.scan.copper_img import _silk_copper

    copper = np.zeros((60, 80), bool)
    copper[10:18, :] = True  # trace A
    copper[26:34, :] = True  # trace B, 8 px below
    silk = np.zeros_like(copper)
    silk[15:29, 10:70] = True  # a 14 px stroke over both edges and the whole gap
    laminate = ~copper & ~silk
    copper &= ~silk
    sure, unsure = _silk_copper(silk, copper, laminate)
    assert not sure[21, 40]  # the gap is not drawn as copper
    assert unsure[21, 40]  # it is left for a probe


def test_silkscreen_inside_a_pour_stays_copper() -> None:
    import numpy as np

    from rea_pcb.scan.copper_img import _silk_copper

    copper = np.zeros((60, 80), bool)
    copper[5:55, 5:75] = True  # one pour
    silk = np.zeros_like(copper)
    silk[25:32, 20:60] = True  # a letter's bar inside it
    laminate = ~copper
    copper &= ~silk
    sure, unsure = _silk_copper(silk, copper, laminate)
    assert sure[28, 40] and not unsure.any()
