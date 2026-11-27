"""Tests for scan/probes.py: which unclear copper to ask about, and what the answers draw."""

from __future__ import annotations

from shapely.geometry import LineString, Polygon, box

from rea_pcb.copper import find_groups
from rea_pcb.pcb_model import PadGeom, PartGeom, PcbModel, board_from_model
from rea_pcb.scan.probes import Unclear, settle

_EMPTY = Polygon()


def _pad_part(ref: str, x: float, y: float) -> PartGeom:
    return PartGeom(
        ref, "", "TP", "top", x, y, 0.0, (PadGeom("1", x, y, 40, 40, 0.0, False, "top", 0.0),)
    )


_PARTS = (_pad_part("A", 0, 0), _pad_part("B", 400, 0), _pad_part("C", 200, 300))


def _joined(copper: dict, a: str, b: str) -> bool:
    model = PcbModel("t", box(-100, -100, 600, 500), _PARTS, copper, ())
    return any({(a, "1"), (b, "1")} <= g for g in find_groups(board_from_model(model)))


def _faint(*pts: tuple[float, float]) -> Unclear:
    return Unclear("probe", "top", LineString(pts).buffer(5), True, None)


def test_a_chain_through_floating_copper_is_one_question() -> None:
    island = box(190, -10, 210, 10)  # confident copper that touches no pad
    base = {"top": island, "bottom": _EMPTY}
    unclear = [_faint((0, 0), (200, 0)), _faint((200, 0), (400, 0))]
    copper, questions = settle(base, unclear, _PARTS, (), {})
    assert [q.key for q in questions] == ["A.1|B.1"]
    assert _joined(copper, "A", "B")  # unanswered: kept
    copper, questions = settle(base, unclear, _PARTS, (), {"A.1|B.1": False})
    assert questions == [] and not _joined(copper, "A", "B")
    copper, _ = settle(base, unclear, _PARTS, (), {"A.1|B.1": True})
    assert _joined(copper, "A", "B")


def test_an_area_joining_three_nets_asks_two_questions() -> None:
    y = Unclear(
        "probe",
        "top",
        LineString([(0, 0), (200, 0), (400, 0)])
        .union(LineString([(200, 0), (200, 300)]))
        .buffer(5),
        True,
        None,
    )
    base = {"top": _EMPTY, "bottom": _EMPTY}
    _, questions = settle(base, [y], _PARTS, (), {})
    assert sorted(q.key for q in questions) == ["A.1|B.1", "A.1|C.1"]
    copper, questions = settle(base, [y], _PARTS, (), {"A.1|B.1": True, "A.1|C.1": False})
    assert not _joined(copper, "A", "C")  # never draws a connection the meter denied
    assert [q.kind for q in questions] == ["undrawable"]  # A-B measured but cannot be drawn alone


def test_area_touching_one_net_is_kept_silently() -> None:
    stub = _faint((0, 0), (100, 0))
    copper, questions = settle({"top": _EMPTY, "bottom": _EMPTY}, [stub], _PARTS, (), {})
    assert questions == [] and copper["top"].intersects(stub.geom)


def test_bridge_is_off_until_measured() -> None:
    bridge = Unclear(
        "bridge", "top", LineString([(0, 0), (400, 0)]).buffer(5), False, (("A", "1"), ("B", "1"))
    )
    base = {"top": _EMPTY, "bottom": _EMPTY}
    copper, questions = settle(base, [bridge], _PARTS, (), {})
    assert [(q.kind, q.pads) for q in questions] == [("bridge", (("A", "1"), ("B", "1")))]
    assert not _joined(copper, "A", "B")
    copper, _ = settle(base, [bridge], _PARTS, (), {"A.1|B.1": True})
    assert _joined(copper, "A", "B")
