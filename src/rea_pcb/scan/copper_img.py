"""Copper per side from the bare scans (mask left on), plus what the image cannot decide.

Per side: bright metal is split by stroke width into silkscreen (thin) and exposed pads
(copper). The rest of the mask area is split into copper and laminate by 2-cluster k-means in
Lab; pixels halfway between the clusters are uncertain unless they are only an edge band. What
lies under silkscreen is judged from across each stroke (see _under_silk). A side whose clusters
are too close in colour asks for the mask to be stripped and rescanned.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass

import cv2
import numpy as np
from shapely import union_all
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

from rea_pcb.pcb_model import Side
from rea_pcb.scan.align import Aligned, geom_to_mask, mask_to_geom

logger = logging.getLogger(__name__)

# ponytail: tuned on synthetic scans; retune all four on the first real scans (scan plan Task 11)
MIN_CONTRAST = 12.0  # Lab distance between the copper and laminate clusters
SILK_MAX_STROKE_MILS = 12.0  # bright strokes thinner than this are silkscreen, not pads
_RING_MIN_MILS = 3.0  # thinner bright rims around holes are blur, not a pad's ring
_RING_COVER = 0.6  # share of a hole's rim a pad's ring covers (a letter touching it covers less)
_BRIGHT_L, _MAX_CHROMA = 165, 25  # silver pads and silkscreen (OpenCV 8-bit Lab)
_GOLD_L, _GOLD_B = 150, 35  # ENIG pads: bright and yellow
_HALF_BAND = 0.2  # |t - 0.5| below this is undecided
_EDGE_PX = 3  # undecided regions thinner than this are just blurred edges
_SIDES: tuple[Side, Side] = ("top", "bottom")


@dataclass(frozen=True)
class CopperResult:
    """Copper (including exposed pads), exposed pads alone, and undecided areas, per side."""

    copper: Mapping[Side, BaseGeometry]
    exposed: Mapping[Side, BaseGeometry]
    uncertain: Mapping[Side, BaseGeometry]
    rescan: tuple[Side, ...]


def _disk(px: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))


def _rings(labels: np.ndarray, n: int, holes: np.ndarray) -> np.ndarray:
    """Bright components that surround a hole (most of its rim): a pad's ring, not a letter."""
    h_n, h_labels = cv2.connectedComponents(holes)
    if h_n <= 1:
        return np.zeros(n, bool)
    near = cv2.dilate(h_labels.astype(np.float32), _disk(3)).astype(np.int32)
    rim = (near > 0) & (h_labels == 0)
    rim_size = np.bincount(near[rim], minlength=h_n)
    lit = rim & (labels > 0)
    pairs, counts = np.unique(labels[lit].astype(np.int64) * h_n + near[lit], return_counts=True)
    ring = np.zeros(n, bool)
    cover = counts / np.maximum(rim_size[pairs % h_n], 1)
    ring[(pairs // h_n)[cover >= _RING_COVER]] = True
    return ring


def _split_bright(
    bright: np.ndarray, ppm: float, holes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Bright components -> (pads, silkscreen) masks by their widest stroke.

    Anything touching a hole is a pad's ring: silkscreen is never printed there.
    """
    n, labels = cv2.connectedComponents(bright)
    half_width = cv2.distanceTransform(bright, cv2.DIST_L2, 3)
    widest = np.zeros(n, np.float32)
    np.maximum.at(widest, np.asarray(labels, np.int32).ravel(), half_width.ravel())
    thin = 2 * widest / ppm < SILK_MAX_STROKE_MILS
    thin[0] = False
    thin &= ~(_rings(labels, n, holes) & (2 * widest / ppm >= _RING_MIN_MILS))
    thin[0] = False
    silk = thin[labels] & (bright > 0)
    pads = (bright > 0) & ~silk
    return pads.astype(np.uint8) * 255, silk.astype(np.uint8) * 255


def _first_outside(
    silk: np.ndarray,
    copper: np.ndarray,
    laminate: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    uy: np.ndarray,
    ux: np.ndarray,
) -> np.ndarray:
    """Class of the first pixel outside the strokes, walking from (ys, xs) along (uy, ux).

    1 copper, 0 laminate, 2 anything else, -1 not reached within 40 px.
    """
    h, w = silk.shape
    found = np.full(len(ys), -1, np.int8)
    for step in range(1, 40):
        qy = np.clip(np.round(ys + uy * step).astype(int), 0, h - 1)
        qx = np.clip(np.round(xs + ux * step).astype(int), 0, w - 1)
        leave = (found == -1) & ~silk[qy, qx]
        found[leave] = np.where(copper[qy, qx], 1, np.where(laminate[qy, qx], 0, 2))[leave]
        if not (found == -1).any():
            break
    return found


def _under_silk(
    silk: np.ndarray, copper: np.ndarray, laminate: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """What lies under silkscreen strokes, judged straight across each stroke, then along it.

    Across: the nearest pixel outside the stroke, and the first one past the stroke going on
    straight. Copper on both sides -> copper (a trace crossed by a letter stays whole); laminate
    on both -> laminate (a letter lying across a gap never bridges it). Only when the two sides
    differ, look along the stroke: copper at both ends -> copper (a letter's bar lying on a
    trace), laminate at both ends -> laminate. Anything else stays undecided.
    """
    _, labels = cv2.distanceTransformWithLabels(
        silk.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    zr, zc = np.nonzero(~silk)  # label k is the k-th pixel outside the strokes, raster order
    ys, xs = np.nonzero(silk)
    k = labels[ys, xs] - 1
    ny, nx = zr[k], zc[k]
    dy, dx = (ys - ny).astype(np.float32), (xs - nx).astype(np.float32)
    norm = np.maximum(np.hypot(dy, dx), 1e-6)
    uy, ux = dy / norm, dx / norm
    near = np.where(copper[ny, nx], 1, np.where(laminate[ny, nx], 0, 2))
    far = _first_outside(silk, copper, laminate, ys, xs, uy, ux)
    cu_px = (near == 1) & (far == 1)
    lam_px = (near == 0) & (far == 0)
    mixed = ~cu_px & ~lam_px & (near != 2) & (far != 2)
    if mixed.any():
        my, mx = ys[mixed], xs[mixed]
        a = _first_outside(silk, copper, laminate, my, mx, -ux[mixed], uy[mixed])
        b = _first_outside(silk, copper, laminate, my, mx, ux[mixed], -uy[mixed])
        cu_px[mixed] = (a == 1) & (b == 1)
        lam_px[mixed] = (a == 0) & (b == 0)
    cu = np.zeros(silk.shape, bool)
    lam = np.zeros(silk.shape, bool)
    cu[ys, xs] = cu_px
    lam[ys, xs] = lam_px
    return cu, lam


def _silk_copper(
    silk: np.ndarray, copper: np.ndarray, laminate: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(copper, unclear) under silkscreen. Inferred copper that would join two copper areas
    that are separate outside the silkscreen is unclear: the probe logic asks about it only when
    the two areas belong to different nets.
    """
    under_cu, under_lam = _under_silk(silk, copper, laminate)
    outside_n, outside = cv2.connectedComponents(copper.astype(np.uint8), connectivity=8)
    n, inferred = cv2.connectedComponents(under_cu.astype(np.uint8), connectivity=8)
    risky = np.zeros(silk.shape, bool)
    for k in range(1, n):
        rows, cols = np.nonzero(inferred == k)
        r0, r1 = max(rows.min() - 1, 0), rows.max() + 2
        c0, c1 = max(cols.min() - 1, 0), cols.max() + 2
        piece = (inferred[r0:r1, c0:c1] == k).astype(np.uint8)
        rim = cv2.dilate(piece, np.ones((3, 3), np.uint8)) > 0
        touched = set(np.unique(outside[r0:r1, c0:c1][rim]).tolist()) - {0}
        if len(touched) >= 2:
            risky[r0:r1, c0:c1] |= piece > 0
    unclear = silk & ~(under_cu & ~risky) & ~under_lam
    return under_cu & ~risky, unclear


def _side(
    a: Aligned, side: Side, inside: np.ndarray, holes: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    lab = cv2.cvtColor(a.images[f"bare_{side}"], cv2.COLOR_RGB2LAB)
    lum = lab[..., 0].astype(np.int16)
    da = lab[..., 1].astype(np.int16) - 128
    db = lab[..., 2].astype(np.int16) - 128
    chroma = np.hypot(da, db)
    metal = ((lum > _BRIGHT_L) & (chroma < _MAX_CHROMA)) | ((lum > _GOLD_L) & (db > _GOLD_B))
    bright = (metal & (inside > 0) & (holes == 0)).astype(np.uint8) * 255
    pads, silk = _split_bright(bright, a.px_per_mil, holes)
    pads = cv2.dilate(pads, _disk(2))  # the blurred rim of a pad is still the pad
    silk = np.where(pads > 0, 0, cv2.dilate(silk, _disk(2))).astype(np.uint8)
    area = (inside > 0) & (holes == 0) & (pads == 0) & (silk == 0)

    pixels = lab[area].astype(np.float32)
    cv2.setRNGSeed(0)
    sample = pixels[:: max(1, len(pixels) // 60000)]
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1)
    _, _, centres = cv2.kmeans(sample, 2, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    lam, cu = sorted(centres, key=lambda c: float(c[0]))
    contrast = float(np.linalg.norm(cu - lam))
    if contrast < MIN_CONTRAST:
        logger.warning(
            "%s: copper contrast %.1f < %.1f, asking for a rescan", side, contrast, MIN_CONTRAST
        )
        return pads, pads * 0, (area | (silk > 0)).astype(np.uint8) * 255, True

    d = cu - lam
    t = np.zeros(lum.shape, np.float32)
    t[area] = (pixels - lam) @ d / float(d @ d)
    undecided = (area & (np.abs(t - 0.5) < _HALF_BAND)).astype(np.uint8) * 255
    undecided = cv2.morphologyEx(undecided, cv2.MORPH_OPEN, _disk(_EDGE_PX // 2 + 1))
    copper = (area & (t > 0.5) & (undecided == 0)) | (pads > 0)
    laminate = area & (t <= 0.5) & (undecided == 0)
    plated = copper | (holes > 0)  # a hole's own wall counts as copper next to a stroke
    under_cu, unsure_silk = _silk_copper(silk > 0, plated, laminate)
    copper |= under_cu
    uncertain = ((undecided > 0) | (unsure_silk > 0)) & ~copper
    logger.debug("%s: contrast %.1f", side, contrast)
    return (
        copper.astype(np.uint8) * 255,
        pads,
        uncertain.astype(np.uint8) * 255,
        False,
    )


def find_copper(a: Aligned) -> CopperResult:
    """Find copper on both sides of the aligned bare scans."""
    inside = cv2.erode(geom_to_mask(a, a.outline), _disk(3))
    holes = geom_to_mask(
        a, union_all([Point(x, y).buffer(d / 2 + 2 / a.px_per_mil) for x, y, d in a.holes])
    )
    copper: dict[Side, BaseGeometry] = {}
    exposed: dict[Side, BaseGeometry] = {}
    uncertain: dict[Side, BaseGeometry] = {}
    rescan: list[Side] = []
    for side in _SIDES:
        cu, pads, unc, ask = _side(a, side, inside, holes)
        copper[side] = mask_to_geom(a, cu)
        exposed[side] = mask_to_geom(a, pads)
        uncertain[side] = mask_to_geom(a, unc)
        if ask:
            rescan.append(side)
    return CopperResult(copper, exposed, uncertain, tuple(rescan))
