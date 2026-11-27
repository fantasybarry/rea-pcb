"""Designators and part markings read offline (RapidOCR, models inside the package).

Bottom-side images are mirrored back before reading. Designators come from the whole side at two
quarter turns; markings from an enlarged crop of each body. Parts without a readable designator
get one by kind (U, D, R, C, J), numbered after the highest existing one, in reading order.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import cv2
import numpy as np
from shapely.geometry import Polygon

from rea_pcb.pcb_model import Side
from rea_pcb.scan.align import Aligned, geom_to_mask, px_to_frame, to_px
from rea_pcb.scan.parts_img import FoundPart
from rea_pcb.symbols import UNMEASURED

logger = logging.getLogger(__name__)

_DESIGNATOR = re.compile(r"^[A-Z]{1,3}\d{1,4}$")
_MAX_DIST = 300.0  # mils from a designator's box to its part's body
_MIN_SCORE = 0.85  # a weaker reading of a designator is dropped; the part gets one assigned
_DARK_BODY = 80  # 8-bit Lab lightness: resistors are dark, ceramic capacitors are not
_INK_L, _INK_CHROMA = 200, 25  # white print in 8-bit Lab
_TWO_PIN = frozenset({"R", "C", "L", "D", "F", "FB", "Z", "ZD", "LED"})
_MULTI_PIN = frozenset({"U", "IC", "Q", "VR", "Y"})


@dataclass(frozen=True)
class TextHit:
    """Text read on one side, with its box in frame mils."""

    text: str
    score: float
    box: Polygon
    side: Side


@lru_cache(maxsize=1)
def _engine() -> Any:
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def _ocr(img: np.ndarray) -> list[tuple[np.ndarray, str, float]]:
    result, _ = _engine()(np.ascontiguousarray(img))
    return [(np.array(box, float), str(text), float(score)) for box, text, score in result or []]


def _clean(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def _unturn(pts: np.ndarray, k: int, shape: tuple[int, ...]) -> np.ndarray:
    """Points in np.rot90(img, k) back to img's (col, row)."""
    h, w = shape[:2]
    c, r = pts[:, 0], pts[:, 1]
    if k == 1:
        return np.column_stack([w - 1 - r, c])
    if k == 3:
        return np.column_stack([r, h - 1 - c])
    return pts


def _ink(img: np.ndarray) -> np.ndarray:
    """Only the white print (silkscreen, markings), as black on white: easier to read."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.int16)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    ink = (lab[..., 0] > _INK_L) & (chroma < _INK_CHROMA)
    return cv2.cvtColor(np.where(ink, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)


def read_text(a: Aligned, side: Side) -> tuple[TextHit, ...]:
    """Every word on one side's populated scan: read from the photo and from its white print."""
    img = a.images[side][:, ::-1] if side == "bottom" else a.images[side]
    hits: list[TextHit] = []
    for source in (img, _ink(img)):
        for k in (0, 1):
            for box, text, score in _ocr(np.rot90(source, k)):
                pts = _unturn(box, k, img.shape)
                if side == "bottom":
                    pts[:, 0] = img.shape[1] - 1 - pts[:, 0]
                poly = Polygon(px_to_frame(a, pts[:, 0], pts[:, 1])).buffer(0)
                hits.extend(TextHit(word, score, poly, side) for word in text.split())
    best: list[TextHit] = []  # the same word found twice: keep the better reading
    for h in sorted(hits, key=lambda h: -h.score):
        if not any(_clean(b.text) == _clean(h.text) and b.box.intersects(h.box) for b in best):
            best.append(h)
    return tuple(best)


def _kind(a: Aligned, part: FoundPart) -> str:
    sides = {p.side for p in part.pads}
    if sides >= {"top", "bottom"} or part.package.startswith("HDR"):
        return "J"
    if len(part.pads) >= 3:
        return "U"
    if part.pin1_seen:
        return "D"
    lightness = cv2.cvtColor(a.images[part.side], cv2.COLOR_RGB2LAB)[..., 0]
    inner = part.body.buffer(-2)
    body = geom_to_mask(a, inner if not inner.is_empty else part.body) > 0
    return "R" if float(np.median(lightness[body])) < _DARK_BODY else "C"  # text is not the body


def _fits(ref: str, part: FoundPart) -> bool:
    prefix = ref.rstrip("0123456789")
    if prefix in _TWO_PIN:
        return len(part.pads) == 2
    if prefix in _MULTI_PIN:
        return len(part.pads) >= 3
    return True


def assign_designators(
    a: Aligned, parts: Sequence[FoundPart], hits: Sequence[TextHit]
) -> tuple[tuple[str, bool], ...]:
    """(designator, assigned_by_app) for each part, in the order of parts."""
    strongest: dict[str, int] = {}  # designators are unique: only the best reading of each counts
    for hi, h in enumerate(hits):
        ref = _clean(h.text)
        if _DESIGNATOR.match(ref) and h.score >= _MIN_SCORE:
            if ref not in strongest or h.score > hits[strongest[ref]].score:
                strongest[ref] = hi
    pairs = []
    for ref, hi in strongest.items():
        h = hits[hi]
        if any(h.box.intersection(p.body).area > 0.5 * h.box.area for p in parts):
            continue  # printed on a body: a marking such as SM4007, not a designator
        for pi, part in enumerate(parts):
            both = {p.side for p in part.pads} >= {"top", "bottom"}
            if part.side == h.side or both:
                d = float(h.box.distance(part.body))
                if d <= _MAX_DIST:
                    pairs.append((d + (0 if _fits(ref, part) else _MAX_DIST), hi, pi, ref))
    refs: dict[int, str] = {}
    used_hits: set[int] = set()
    for _, hi, pi, ref in sorted(pairs):
        if hi not in used_hits and pi not in refs and ref not in refs.values():
            refs[pi] = ref
            used_hits.add(hi)
    highest: dict[str, int] = {}
    for ref in refs.values():
        m = re.match(r"([A-Z]+)(\d+)$", ref)
        if m:
            highest[m[1]] = max(highest.get(m[1], 0), int(m[2]))
    missing = [pi for pi in range(len(parts)) if pi not in refs]
    missing.sort(key=lambda pi: (-parts[pi].body.centroid.y, parts[pi].body.centroid.x))
    for pi in missing:
        prefix = _kind(a, parts[pi])
        highest[prefix] = highest.get(prefix, 0) + 1
        refs[pi] = f"{prefix}{highest[prefix]}"
    logger.debug("%d designators read, %d assigned", len(parts) - len(missing), len(missing))
    return tuple((refs[pi], pi in missing) for pi in range(len(parts)))


def _join(found: Sequence[tuple[np.ndarray, str, float]]) -> str:
    """Fragments in reading order; touching pieces are one word, overlapping ones share letters."""
    height = float(np.median([b[:, 1].max() - b[:, 1].min() for b, _, _ in found])) or 1.0
    lines: list[list[tuple[np.ndarray, str, float]]] = []
    for f in sorted(found, key=lambda f: float(f[0][:, 1].mean())):
        if (
            lines
            and abs(float(f[0][:, 1].mean()) - float(lines[-1][-1][0][:, 1].mean())) < height / 2
        ):
            lines[-1].append(f)
        else:
            lines.append([f])
    words = []
    for line in lines:
        text, right = "", None
        for box, word, _ in sorted(line, key=lambda f: float(f[0][:, 0].min())):
            gap = None if right is None else float(box[:, 0].min()) - right
            if gap is not None and gap < 0:  # overlapping reads of one word: drop shared letters
                shared = next(
                    (n for n in range(min(3, len(word)), 0, -1) if text.endswith(word[:n])), 0
                )
                text += word[shared:]
            elif gap is not None and gap < 0.3 * height:
                text += word
            else:
                text += (" " if text else "") + word
            right = float(box[:, 0].max())
        words.append(text)
    return " ".join(words)


def read_markings(a: Aligned, parts: Sequence[FoundPart]) -> tuple[tuple[str, float], ...]:
    """(text, score) printed on each body; plain 2-pad parts with nothing printed: unmeasured."""
    out = []
    for part in parts:
        x0, y0, x1, y1 = part.body.bounds
        c0, r0 = to_px(a, x0 - 5, y1 + 5)
        c1, r1 = to_px(a, x1 + 5, y0 - 5)
        rows, cols = slice(max(r0, 0), r1), slice(max(c0, 0), c1)
        crop = a.images[part.side][rows, cols].copy()
        outside = geom_to_mask(a, part.body)[rows, cols] == 0
        if outside.all():
            out.append(("", 0.0))
            continue
        crop[outside] = np.median(crop[~outside], axis=0)  # neighbours' silkscreen is not ours
        if part.side == "bottom":
            crop = crop[:, ::-1]
        if crop.size == 0:
            out.append(("", 0.0))
            continue
        scale = max(1.0, 96 / min(crop.shape[:2]))
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        best, best_key = ("", 0.0), -1.0
        for k in (0, 1):  # best mean score; a reading split into fragments loses a little
            found = [(b, t.strip(), s) for b, t, s in _ocr(np.rot90(crop, k)) if t.strip()]
            if found:
                score = float(np.mean([s for _, _, s in found]))
                key = score - 0.02 * (len(found) - 1)
                if key > best_key:
                    best, best_key = (_join(found), score), key
        if not best[0] and len(part.pads) == 2 and not part.pin1_seen:
            best = (UNMEASURED, 1.0)
        out.append(best)
    return tuple(out)
