"""Render five synthetic flatbed scans of a PcbModel, with the transforms saved as ground truth.

Frame convention shared with rea_pcb.scan.align: the board frame is the backlit scan's pixel frame
converted to true mils (x right, y up, origin at the image's bottom-left), top view.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely import union_all
from shapely.affinity import affine_transform
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiPoint,
    MultiPolygon,
    Point,
    Polygon,
    box,
)
from shapely.geometry.base import BaseGeometry

from rea_pcb.pcb_model import PadGeom, PartGeom, PcbModel, Side, ViaGeom, pad_polygon
from rea_pcb.scan.scan_io import SCAN_NAMES, Calibration

_LID = (246, 246, 244)
_SILVER = (192, 192, 186)
_GOLD = (214, 176, 70)
_SILK = (238, 238, 232)
_MASKS = {"green": ((24, 84, 36), (72, 142, 64)), "black": ((22, 22, 24), (30, 30, 32))}
_PAD_PX = 20
_MARGIN_MILS = 300.0


@dataclass(frozen=True)
class Plant:
    """A planted feature in model mils: silkscreen text, a faint trace, or a bare drilled hole.

    A hole goes through the board, so it shows on every scan whatever its side; width is its
    diameter.
    """

    kind: Literal["silk", "faint", "hole", "bridge", "body"]
    side: Side
    points: tuple[
        tuple[float, float], ...
    ]  # silk: (top-left,); faint: (start, end); hole: (centre,)
    text: str = "ABC"
    width: float = 10.0


@dataclass(frozen=True)
class SynthConfig:
    """How the fake scans are made. Each scan gets its own placement derived from these."""

    dpi: int = 1200
    rotation_deg: float = 7.0
    flip_axis: Literal["x", "y"] = "y"
    scale_error: float = 0.003  # x only, as a scanner's motor axis would
    noise: float = 4.0
    mask: Literal["green", "black"] = "green"
    seed: int = 0
    shift_mils: float = 0.0  # extra x offset on every scan but backlit (edge tests)
    hide_holes_when_populated: bool = False  # leads and solder fill the holes
    finish: Literal["hasl", "enig"] = "hasl"  # silver or gold exposed pads
    pin1_dots: bool = True
    no_body: tuple[str, ...] = ()  # parts whose body is not drawn (mask-coloured parts)
    tented_vias: float = 0.0  # share of vias whose hole the mask covers (reflected light only)
    designators: bool = True  # silkscreen designators (off: a board with none printed)
    plants: tuple[Plant, ...] = ()


def _polys(geom: BaseGeometry) -> Iterator[Polygon]:
    if isinstance(geom, Polygon):
        yield geom
    elif isinstance(geom, MultiPolygon | GeometryCollection):
        for g in geom.geoms:
            yield from _polys(g)


class _Canvas:
    """A top-view raster of the board at the scan's resolution (board-frame pixels)."""

    def __init__(self, model: PcbModel, ppm: float) -> None:
        self.ppm = ppm
        self.minx, self.miny, self.maxx, self.maxy = model.outline.bounds
        self.w = int(math.ceil((self.maxx - self.minx) * ppm)) + 2 * _PAD_PX
        self.h = int(math.ceil((self.maxy - self.miny) * ppm)) + 2 * _PAD_PX
        self.img = np.full((self.h, self.w, 3), _LID, np.uint8)

    def model_to_px(self) -> np.ndarray:
        p = self.ppm
        return np.array(
            [[p, 0, -self.minx * p + _PAD_PX], [0, -p, self.maxy * p + _PAD_PX], [0, 0, 1]]
        )

    def px(self, x: float, y: float) -> tuple[float, float]:
        return (x - self.minx) * self.ppm + _PAD_PX, (self.maxy - y) * self.ppm + _PAD_PX

    def fill(self, geom: BaseGeometry, color: tuple[int, int, int]) -> None:
        for poly in _polys(geom):
            if poly.is_empty:
                continue
            rings = [poly.exterior, *poly.interiors]
            pts = [np.round([self.px(x, y) for x, y in r.coords]).astype(np.int32) for r in rings]
            cv2.fillPoly(self.img, pts, color)

    def text(
        self,
        s: str,
        x: float,
        y: float,
        h_mils: float,
        color: tuple[int, int, int],
        mirror: str | None,
    ) -> None:
        """Draw s with its top-left at (x, y) mils; mirrored when it sits on the bottom side."""
        font = ImageFont.load_default(size=max(int(h_mils * self.ppm), 8))
        x0, t, r, b = font.getbbox(s)
        patch = Image.new("L", (r - x0 + 2, b - t + 2), 0)
        ImageDraw.Draw(patch).text((1 - x0, 1 - t), s, fill=255, font=font)
        if mirror == "y":
            patch = patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        elif mirror == "x":
            patch = patch.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        u, v = (int(round(c)) for c in self.px(x, y))
        a = np.asarray(patch) > 128
        hh, ww = a.shape
        if u < 0 or v < 0 or u + ww > self.w or v + hh > self.h:
            return
        self.img[v : v + hh, u : u + ww][a] = color

    def text_size_mils(self, s: str, h_mils: float) -> tuple[float, float]:
        font = ImageFont.load_default(size=max(int(h_mils * self.ppm), 8))
        x0, t, r, b = font.getbbox(s)
        return (r - x0) / self.ppm, (b - t) / self.ppm


def body_polygon(part: PartGeom) -> Polygon:
    """Synthetic body outline: over the pad centres, leads of ICs left half visible."""
    centres = MultiPoint([(p.x, p.y) for p in part.pads])
    small = min(min(p.w, p.h) for p in part.pads)
    rect = centres.minimum_rotated_rectangle
    if len(part.pads) >= 3:
        typical = sorted(max(p.w, p.h) for p in part.pads)[len(part.pads) // 2]
        shrunk = rect.buffer(-0.5 * typical, join_style="mitre")  # leads half visible
        if isinstance(shrunk, Polygon) and not shrunk.is_empty:
            return shrunk
    grown = rect.buffer(0.35 * small, cap_style="square", join_style="mitre")
    return grown if isinstance(grown, Polygon) else box(*grown.bounds)


def _side_pads(model: PcbModel, side: Side) -> BaseGeometry:
    return union_all(
        [pad_polygon(p) for q in model.parts for p in q.pads if p.side in (side, None)]
    )


def _holes(model: PcbModel, cfg: SynthConfig) -> list[tuple[float, float, float]]:
    out = [(v.x, v.y, v.hole) for v in model.vias]
    out += [(p.x, p.y, p.hole) for q in model.parts for p in q.pads if p.hole > 0]
    out += [(*p.points[0], p.width) for p in cfg.plants if p.kind == "hole"]
    return out


def _marking(part: PartGeom) -> str | None:
    if part.ref.startswith("R") and "(" in part.comment:
        code = part.comment.split("(", 1)[1].split(")", 1)[0]
        return code if code.isascii() and code else None
    if part.ref.startswith("C") or not part.comment:
        return None
    word = part.comment.split()[0]
    return word if word.isascii() else None


def _draw_side(
    c: _Canvas, model: PcbModel, side: Side, populated: bool, cfg: SynthConfig
) -> dict[str, str]:
    """Draw one side; return what text was drawn: {ref: designator or marking}."""
    drawn: dict[str, str] = {}
    laminate, copper = _MASKS[cfg.mask]
    mirror = cfg.flip_axis if side == "bottom" else None
    c.fill(model.outline, laminate)
    vias = [Point(v.x, v.y).buffer(v.diameter / 2) for v in model.vias]
    pads = _side_pads(model, side)
    c.fill(union_all([model.copper[side], pads, *vias]), copper)
    mid = tuple((a + b) // 2 for a, b in zip(laminate, copper, strict=True))
    for plant in (p for p in cfg.plants if p.side == side and p.kind == "faint"):
        c.fill(LineString(plant.points).buffer(plant.width / 2), mid)  # under the pads
    c.fill(pads, _GOLD if cfg.finish == "enig" else _SILVER)
    for plant in (p for p in cfg.plants if p.side == side and p.kind == "silk"):
        c.text(plant.text, *plant.points[0], 40, _SILK, mirror)
    for plant in (p for p in cfg.plants if p.side == side and p.kind == "bridge"):
        c.fill(LineString(plant.points).buffer(plant.width / 2), _SILVER)  # solder left behind
    parts = [p for p in model.parts if p.side == side]
    bodies = {p.ref: body_polygon(p) for p in parts}
    obstacles = union_all([pads, *bodies.values()]).buffer(10)  # silkscreen may cross traces
    for part in parts if cfg.designators else []:  # designator in the first free spot
        x1, y1, x2, y2 = bodies[part.ref].bounds
        done = False
        for h in (40.0, 32.0):
            tw, th = c.text_size_mils(part.ref, h)
            for gap in (20.0, 45.0, 75.0):
                spots = [
                    (x1, y2 + gap + th),
                    (x1, y1 - gap),
                    (x1 - gap - tw, y2),
                    (x2 + gap, y2),
                    (x2 - tw, y2 + gap + th),
                    (x2 - tw, y1 - gap),
                    (x1 - gap - tw, y1 + th),
                    (x2 + gap, y1 + th),
                ]
                for sx, sy in spots:
                    spot = box(sx, sy - th, sx + tw, sy)
                    if model.outline.buffer(-10).contains(spot) and not spot.intersects(obstacles):
                        c.text(part.ref, sx, sy, h, _SILK, mirror)
                        obstacles = obstacles.union(spot.buffer(10))
                        drawn[f"designator:{part.ref}"] = part.ref
                        done = True
                        break
                if done:
                    break
            if done:
                break
    if not (populated and cfg.hide_holes_when_populated):
        for i, (x, y, d) in enumerate(_holes(model, cfg)):  # before the bodies: they hide holes
            if i < len(model.vias) and (i * 7) % 10 < cfg.tented_vias * 10:
                continue  # tented: the mask covers it, no lid shows through
            c.fill(Point(x, y).buffer(d / 2), _LID)
    if populated:
        for plant in (p for p in cfg.plants if p.side == side and p.kind == "body"):
            c.fill(
                Point(*plant.points[0]).buffer(plant.width / 2, cap_style="square"), (26, 26, 28)
            )
        for part in (p for p in parts if p.ref not in cfg.no_body):
            body = bodies[part.ref]
            dark = (170, 128, 78) if part.ref.startswith("C") else (26, 26, 28)
            c.fill(body, dark)
            bx1, by1, bx2, by2 = body.bounds
            short = min(bx2 - bx1, by2 - by1)
            pad1 = next((p for p in part.pads if p.number == "1"), part.pads[0])
            centre = body.centroid
            if len(part.pads) >= 3 and cfg.pin1_dots:
                dot = Point(
                    centre.x + 0.45 * (pad1.x - centre.x), centre.y + 0.45 * (pad1.y - centre.y)
                )
                c.fill(dot.buffer(0.15 * short).intersection(body), (226, 226, 226))
            if part.ref.startswith("D"):  # a stripe across the body at the cathode end
                pad2 = next(p for p in part.pads if p is not pad1)
                ux, uy = pad2.x - pad1.x, pad2.y - pad1.y
                length = math.hypot(ux, uy)
                bx, by = pad1.x + 0.08 * ux, pad1.y + 0.08 * uy  # at the end, clear of the marking
                nx, ny = -uy / length * 500, ux / length * 500
                stripe = LineString([(bx - nx, by - ny), (bx + nx, by + ny)])
                c.fill(
                    stripe.buffer(0.06 * length, cap_style="flat").intersection(body),
                    (150, 150, 150),
                )
            mark = _marking(part)
            if mark:
                h = min(0.4 * short, 40.0)
                tw, th = c.text_size_mils(mark, h)
                tx, ty = centre.x, centre.y
                room = bx2 - bx1
                if part.ref.startswith("D"):  # print in the half away from the band
                    far = next(p for p in part.pads if p is not pad1)
                    tx, ty = (centre.x + far.x) / 2, (centre.y + far.y) / 2
                    room = (bx2 - bx1) / 2
                if tw < room:
                    c.text(mark, tx - tw / 2, ty + th / 2, h, (224, 224, 224), mirror)
                    drawn[f"marking:{part.ref}"] = mark
    return drawn


def _draw_backlit(c: _Canvas, model: PcbModel, cfg: SynthConfig) -> None:
    c.fill(model.outline, (74, 74, 74))
    allcu = union_all(
        [*model.copper.values(), _side_pads(model, "top"), _side_pads(model, "bottom")]
    )
    c.fill(allcu, (38, 38, 38))
    for x, y, d in _holes(model, cfg):
        c.fill(Point(x, y).buffer(d / 2), (250, 250, 250))


def _placement(
    c: _Canvas, name: str, k: int, cfg: SynthConfig, rng: np.random.Generator, size: int
) -> np.ndarray:
    """3x3 board-frame px -> scan px: mirror (bottom), rotate, scale error, translate."""
    cx, cy = c.w / 2, c.h / 2
    to0 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], float)
    flip = np.eye(3)
    if name in ("bottom", "bare_bottom"):
        flip = np.diag([-1.0, 1, 1]) if cfg.flip_axis == "y" else np.diag([1.0, -1, 1])
    a = math.radians(cfg.rotation_deg + (0 if name == "backlit" else 13.0 * k))
    rot = np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]])
    scale = np.diag([1 + cfg.scale_error, 1.0, 1.0])
    off = rng.uniform(-100, 100, 2) * c.ppm
    if name != "backlit":
        off[0] += cfg.shift_mils * c.ppm
    to_c = np.array([[1, 0, size / 2 + off[0]], [0, 1, size / 2 + off[1]], [0, 0, 1]])
    return to_c @ scale @ rot @ flip @ to0


def render_scans(model: PcbModel, folder: Path, cfg: SynthConfig) -> Path:
    """Write top, bottom, bare_top, bare_bottom and backlit PNGs plus truth.json into folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    ppm = cfg.dpi / 1000
    truth: dict[str, object] = {"dpi": cfg.dpi, "scale_error": cfg.scale_error}
    for k, name in enumerate(SCAN_NAMES):
        c = _Canvas(model, ppm)
        if name == "backlit":
            _draw_backlit(c, model, cfg)
        else:
            side: Side = "bottom" if name.endswith("bottom") else "top"
            drawn = _draw_side(c, model, side, not name.startswith("bare"), cfg)
            if not name.startswith("bare"):
                text = truth.setdefault("text", {})
                assert isinstance(text, dict)
                text.update(drawn)
        size = int(math.hypot(c.w, c.h) + 2 * _MARGIN_MILS * ppm)
        m = _placement(c, name, k, cfg, rng, size)
        img = cv2.warpAffine(c.img, m[:2], (size, size), flags=cv2.INTER_LINEAR, borderValue=_LID)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        noisy = img.astype(np.float32) + rng.normal(0, cfg.noise, img.shape)
        img = np.clip(noisy, 0, 255).astype(np.uint8)
        Image.fromarray(img).save(folder / f"{name}.png", dpi=(cfg.dpi, cfg.dpi))
        truth[name] = {"affine": (m @ c.model_to_px())[:2].tolist(), "height": size}
    (folder / "truth.json").write_text(json.dumps(truth), encoding="utf-8")
    return folder


def to_frame(folder: Path, x: float, y: float) -> tuple[float, float]:
    """Map model mils to the board frame (backlit pixels in true mils, y up)."""
    t = json.loads((Path(folder) / "truth.json").read_text(encoding="utf-8"))
    a = np.array(t["backlit"]["affine"])
    col, row = a @ np.array([x, y, 1.0])
    ppm = t["dpi"] / 1000
    return float(col / (ppm * (1 + t["scale_error"]))), float((t["backlit"]["height"] - row) / ppm)


def calibration_for(cfg: SynthConfig) -> Calibration:
    """The calibration a person would measure for these synthetic scans."""
    return Calibration("synthetic", 1 / (1 + cfg.scale_error), 1.0)


def frame_model(model: PcbModel, folder: Path) -> PcbModel:
    """The model moved into the board frame of these scans (a rotation and a shift)."""
    pts = [(0.0, 0.0), (1000.0, 0.0), (0.0, 1000.0)]
    (ox, oy), (ax, ay), (bx, by) = (to_frame(folder, x, y) for x, y in pts)
    a, d, b, e = (ax - ox) / 1000, (ay - oy) / 1000, (bx - ox) / 1000, (by - oy) / 1000
    turn = math.degrees(math.atan2(d, a))

    def move(x: float, y: float) -> tuple[float, float]:
        return a * x + b * y + ox, d * x + e * y + oy

    def pad(p: PadGeom) -> PadGeom:
        x, y = move(p.x, p.y)
        return PadGeom(p.number, x, y, p.w, p.h, p.rotation + turn, p.round, p.side, p.hole)

    parts = tuple(
        PartGeom(
            q.ref,
            q.comment,
            q.footprint,
            q.side,
            *move(q.x, q.y),
            q.rotation + turn,
            tuple(pad(p) for p in q.pads),
        )
        for q in model.parts
    )
    m = [a, b, d, e, ox, oy]
    outline = affine_transform(model.outline, m)
    assert isinstance(outline, Polygon)
    return PcbModel(
        model.name,
        outline,
        parts,
        {side: affine_transform(g, m) for side, g in model.copper.items()},
        tuple(ViaGeom(*move(v.x, v.y), v.diameter, v.hole) for v in model.vias),
    )
