"""Tests for scan/assemble.py: scans -> PcbModel with flags, probes and answers."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest
from synth import Plant, SynthConfig, calibration_for, frame_model, render_scans, to_frame
from test_scan_copper import _close_pads_of_two_nets

from rea_pcb.copper import find_groups
from rea_pcb.model import Groups, PadKey
from rea_pcb.pcb_model import PcbModel, board_from_model
from rea_pcb.scan.assemble import Observation, ScanAnswers, build, observe

_NO_ANSWERS = ScanAnswers({}, {}, {})


def _translate(model: PcbModel, frame: PcbModel) -> dict[PadKey, PadKey]:
    """Found (ref, number) -> true (ref, number), by pad position."""
    truth = [((p.x, p.y), (q.ref, p.number)) for q in frame.parts for p in q.pads]
    out = {}
    for q in model.parts:
        for p in q.pads:
            pos, key = min(truth, key=lambda t: math.dist(t[0], (p.x, p.y)))
            assert math.dist(pos, (p.x, p.y)) < 5, (q.ref, p.number)
            out[(q.ref, p.number)] = key
    return out


def _true_side_groups(model: PcbModel, frame: PcbModel) -> Groups:
    """The model's netlist written in true pad positions (numbers of 2-pad parts ignored)."""
    names = _translate(model, frame)
    return frozenset(frozenset(names[k] for k in g) for g in find_groups(board_from_model(model)))


@pytest.fixture(scope="module")
def hl_obs(hl_scans: Path) -> Observation:
    return observe(hl_scans, calibration_for(SynthConfig()), [])


def _probe_nets(
    result: object, frame: PcbModel, truth: Groups
) -> list[tuple[frozenset, frozenset]]:
    """Each probe's two pads, as the true nets they belong to."""
    names = _translate(result.model, frame)  # type: ignore[attr-defined]
    net = {k: g for g in truth for k in g}
    return [
        (net[names[f.probe[0]]], net[names[f.probe[1]]])
        for f in result.flags  # type: ignore[attr-defined]
        if f.kind == "probe" and f.probe is not None
    ]


def test_clean_board_asks_only_safe_probes(
    hl_model: PcbModel, hl_scans: Path, hl_obs: Observation
) -> None:
    result = build(hl_obs, _NO_ANSWERS)
    truth = find_groups(board_from_model(hl_model))
    frame = frame_model(hl_model, hl_scans)
    assert [f for f in result.flags if f.kind in ("bridge", "rescan", "undrawable", "loose")] == []
    probes = _probe_nets(result, frame, truth)
    assert len(probes) <= 10  # letters crossing traces: a few meter checks
    assert all(a == b for a, b in probes)  # each asks about a connection that is really there
    assert _true_side_groups(result.model, frame) == truth  # unanswered: kept, which is right
    assert len(result.model.parts) == 43
    assert all(len({p.number for p in q.pads}) == len(q.pads) for q in result.model.parts)


def test_flags_ask_for_pin1_and_unread_markings(hl_obs: Observation) -> None:
    result = build(hl_obs, _NO_ANSWERS)
    kinds = {f.kind for f in result.flags}
    assert "pin1" in kinds  # J1 and J3: pads on both sides
    pin1_refs = {r for f in result.flags if f.kind == "pin1" for r in f.refs}
    assert all(len(next(q for q in result.model.parts if q.ref == r).pads) >= 3 for r in pin1_refs)
    assert [f.id for f in result.flags] == list(range(1, len(result.flags) + 1))


def test_turn_answer_renumbers(hl_obs: Observation) -> None:
    before = build(hl_obs, _NO_ANSWERS)
    sop = next(q for q in before.model.parts if q.footprint == "SOP8")
    turned = build(hl_obs, ScanAnswers({sop.ref: 180}, {}, {}))
    after = next(q for q in turned.model.parts if q.ref == sop.ref)
    one_before = next(p for p in sop.pads if p.number == "1")
    at_same_place = next(p for p in after.pads if (p.x, p.y) == (one_before.x, one_before.y))
    assert at_same_place.number == "5"


def test_part_answer_sets_the_comment(hl_obs: Observation) -> None:
    before = build(hl_obs, _NO_ANSWERS)
    asked = next(f for f in before.flags if f.kind == "marking")
    ref = asked.refs[0]
    after = build(hl_obs, ScanAnswers({}, {ref: {"comment": "CD4013BCM"}}, {}))
    assert next(q for q in after.model.parts if q.ref == ref).comment == "CD4013BCM"
    assert not any(f.kind == "marking" and ref in f.refs for f in after.flags)


def test_faint_trace_becomes_one_probe(hl_model: PcbModel, tmp_path: Path) -> None:
    ka, kb, seg = _close_pads_of_two_nets(hl_model)
    cfg = SynthConfig(plants=(Plant("faint", "top", tuple(seg.coords), width=10),))
    folder = render_scans(hl_model, tmp_path, cfg)
    obs = observe(folder, calibration_for(cfg), [])
    frame = frame_model(hl_model, folder)
    truth = find_groups(board_from_model(hl_model))
    net = {k: g for g in truth for k in g}
    result = build(obs, _NO_ANSWERS)
    planted = [
        f
        for f, (a, b) in zip(
            [f for f in result.flags if f.kind == "probe" and f.probe is not None],
            _probe_nets(result, frame, truth),
            strict=True,
        )
        if {a, b} == {net[ka], net[kb]}
    ]
    assert len(planted) == 1
    key = "|".join(f"{r}.{n}" for r, n in planted[0].probe)  # type: ignore[union-attr]
    no = build(obs, ScanAnswers({}, {}, {key: False}))
    assert _true_side_groups(no.model, frame) == truth
    yes = build(obs, ScanAnswers({}, {}, {key: True}))
    joined = next(g for g in _true_side_groups(yes.model, frame) if ka in g)
    assert kb in joined
    assert key not in {"|".join(f"{r}.{n}" for r, n in f.probe) for f in yes.flags if f.probe}


def test_unchanged_model_without_answers_is_stable(hl_obs: Observation) -> None:
    a, b = build(hl_obs, _NO_ANSWERS), build(hl_obs, _NO_ANSWERS)
    assert [q.ref for q in a.model.parts] == [q.ref for q in b.model.parts]
    assert replace(a, model=b.model) == replace(b, model=b.model)


def _bridge_case(model: PcbModel, ref: str, a: str, b: str, side: str, tmp: Path, width: float):
    part = next(p for p in model.parts if p.ref == ref)
    pa, pb = (next(p for p in part.pads if p.number == n) for n in (a, b))
    cfg = SynthConfig(plants=(Plant("bridge", side, ((pa.x, pa.y), (pb.x, pb.y)), width=width),))  # type: ignore[arg-type]
    folder = render_scans(model, tmp, cfg)
    return observe(folder, calibration_for(cfg), []), frame_model(model, folder)


def test_smd_solder_bridge_is_asked_and_off_by_default(hl_model: PcbModel, tmp_path: Path) -> None:
    obs, frame = _bridge_case(hl_model, "U5", "1", "2", "bottom", tmp_path, 12)
    result = build(obs, _NO_ANSWERS)
    names = _translate(result.model, frame)
    bridges = [f for f in result.flags if f.kind == "bridge"]
    assert len(bridges) == 1 and bridges[0].probe is not None
    assert {names[k] for k in bridges[0].probe} == {("U5", "1"), ("U5", "2")}
    groups = _true_side_groups(result.model, frame)
    assert not any({("U5", "1"), ("U5", "2")} <= g for g in groups)  # not shorted by default
    key = "|".join(f"{r}.{n}" for r, n in bridges[0].probe)
    on = build(obs, ScanAnswers({}, {}, {key: True}))
    assert any({("U5", "1"), ("U5", "2")} <= g for g in _true_side_groups(on.model, frame))


@pytest.mark.parametrize("width", [12.0, 24.0])
def test_tht_solder_bridge_is_asked(hl_model: PcbModel, tmp_path: Path, width: float) -> None:
    from test_scan_holes import _free_spots

    from rea_pcb.pcb_model import PadGeom, PartGeom

    ((hx, hy),) = _free_spots(hl_model, 1)
    pads = (
        PadGeom("1", hx - 25, hy, 40, 40, 0.0, True, None, 14),
        PadGeom("2", hx + 25, hy, 40, 40, 0.0, True, None, 14),
    )
    model = replace(
        hl_model, parts=(*hl_model.parts, PartGeom("J9", "HDR", "HDR1X2", "top", hx, hy, 0.0, pads))
    )
    obs, frame = _bridge_case(model, "J9", "1", "2", "bottom", tmp_path, width)
    result = build(obs, _NO_ANSWERS)
    names = _translate(result.model, frame)
    bridges = [f for f in result.flags if f.kind == "bridge"]
    assert len(bridges) == 1 and bridges[0].probe is not None
    assert {names[k] for k in bridges[0].probe} == {("J9", "1"), ("J9", "2")}
    assert not any({("J9", "1"), ("J9", "2")} <= g for g in _true_side_groups(result.model, frame))


def test_polar_part_in_a_chip_package_asks_for_pin1() -> None:
    from shapely.geometry import box

    from rea_pcb.scan.assemble import _numbers
    from rea_pcb.scan.packages import PadBlob
    from rea_pcb.scan.parts_img import FoundPart

    pads = (PadBlob(0, 20, 40, 40, 0, "top"), PadBlob(80, 20, 40, 40, 0, "top"))
    led = FoundPart(box(0, 0, 80, 40), "top", pads, "0805", "0805", ("1", "2"), False, ())
    assert _numbers(led, 0, "LED3")[1]  # polarity unseen: a guess, so asked
    assert _numbers(led, 0, "D12")[1]
    assert not _numbers(led, 0, "R3")[1]  # a resistor has no polarity
    assert _numbers(led, 180, "LED3")[0] == ("2", "1")  # the answer flips it


def test_a_part_whose_body_was_not_seen_is_flagged(hl_model: PcbModel, tmp_path: Path) -> None:
    from test_scan_holes import _free_spots

    ((bx, by),) = _free_spots(hl_model, 1)
    cfg = SynthConfig(no_body=("U5",), plants=(Plant("body", "top", ((bx, by),), width=60),))
    folder = render_scans(hl_model, tmp_path, cfg)
    result = build(observe(folder, calibration_for(cfg), []), _NO_ANSWERS)
    u5 = next(p for p in frame_model(hl_model, folder).parts if p.ref == "U5")

    def flagged(x: float, y: float) -> bool:
        return any(
            f.box[0] - 2 <= x <= f.box[2] + 2 and f.box[1] - 2 <= y <= f.box[3] + 2
            for f in result.flags
        )

    # every pad of the part whose body was missed lies in some flag (loose pads, or the
    # neighbours that took them and so became unknown packages asking for pin 1)
    assert all(flagged(p.x, p.y) for p in u5.pads)
    bx, by = to_frame(folder, bx, by)
    assert any(
        f.kind == "loose" and f.box[0] <= bx <= f.box[2] and f.box[1] <= by <= f.box[3]
        for f in result.flags
    )
