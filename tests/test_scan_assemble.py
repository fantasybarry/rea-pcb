"""Tests for scan/assemble.py: scans -> PcbModel with flags, probes and answers."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest
from synth import Plant, SynthConfig, calibration_for, frame_model, render_scans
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
    assert [f for f in result.flags if f.kind in ("bridge", "rescan", "undrawable")] == []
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
