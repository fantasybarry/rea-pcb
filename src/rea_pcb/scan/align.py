"""Put all five scans into one board frame: true mils, top view, y up.

The frame is the backlit scan's own pixel grid converted to mils with the scanner calibration.
Each other scan is fitted onto it through the holes (and the outline for the first guess). A
populated scan whose holes are hidden is fitted to its bare scan by image correlation instead.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass

import cv2
import numpy as np
from shapely import union_all
from shapely.geometry import GeometryCollection, MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry

from rea_pcb.model import BoardError
from rea_pcb.scan.register import (
    Affine,
    board_contour,
    bright_blobs,
    fit_points,
    gray,
    px_to_mils,
    rect_guesses,
)
from rea_pcb.scan.scan_io import Calibration, ScanSet

logger = logging.getLogger(__name__)

_MARGIN_MILS = 50.0
_REFLECTIVE_HOLE = 236  # grey level: the white lid seen through a hole (silkscreen comes close)
_MAX_RMS = 3.0  # mils: a hole fit good enough to trust with few holes
_MAX_STRETCH = 0.02  # scanner scale error is well under 1%
_MIN_CORRELATION = 0.7  # ponytail: synthetic real fits 0.96-0.98, a wrong image 0.41; retune
_ORDER = ("backlit", "bare_top", "bare_bottom", "top", "bottom")


@dataclass(frozen=True)
class Aligned:
    """Five scans resampled into one raster over the board frame (mils, y up, top view)."""

    name: str
    px_per_mil: float
    origin: tuple[float, float]  # frame (x, y) of the raster's top-left pixel
    images: Mapping[str, np.ndarray]
    outline: Polygon
    holes: tuple[tuple[float, float, float], ...]  # x, y, diameter in mils
    transforms: Mapping[str, Affine]  # frame mils -> that scan's pixels


def to_px(a: Aligned, x: float, y: float) -> tuple[int, int]:
    """Frame mils to (col, row) in the aligned raster."""
    x0, ytop = a.origin
    return int(round((x - x0) * a.px_per_mil)), int(round((ytop - y) * a.px_per_mil))


def px_to_frame(a: Aligned, cols: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Aligned-raster pixels to frame mils, as an (N, 2) array."""
    x0, ytop = a.origin
    return np.column_stack(
        [x0 + np.asarray(cols, float) / a.px_per_mil, ytop - np.asarray(rows, float) / a.px_per_mil]
    )


def _polys(geom: BaseGeometry) -> list[Polygon]:
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon | GeometryCollection):
        return [p for g in geom.geoms for p in _polys(g)]
    return []


def geom_to_mask(a: Aligned, geom: BaseGeometry) -> np.ndarray:
    """Rasterise frame geometry into a uint8 mask (255 inside) on the aligned grid."""
    mask = np.zeros(a.images["backlit"].shape[:2], np.uint8)
    x0, ytop = a.origin
    for poly in _polys(geom):
        if poly.is_empty:
            continue
        rings = [poly.exterior, *poly.interiors]
        pts = [
            np.round(
                [((x - x0) * a.px_per_mil, (ytop - y) * a.px_per_mil) for x, y in r.coords]
            ).astype(np.int32)
            for r in rings
        ]
        cv2.fillPoly(mask, pts, 255)
    return mask


def mask_to_geom(a: Aligned, mask: np.ndarray) -> BaseGeometry:
    """Vectorise a mask into frame polygons; pixels count as squares, so diagonals touch."""
    contours, hierarchy = cv2.findContours(
        (mask > 0).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        return Polygon()
    x0, ytop = a.origin
    ppm = a.px_per_mil

    def ring(c: np.ndarray) -> list[tuple[float, float]]:
        return [(x0 + u / ppm, ytop - v / ppm) for u, v in c.reshape(-1, 2)]

    polys = []
    for i, c in enumerate(contours):
        if hierarchy[0][i][3] != -1:
            continue
        holes = [
            ring(contours[j])
            for j in range(len(contours))
            if hierarchy[0][j][3] == i and len(contours[j]) >= 3
        ]
        shell = ring(c)
        poly = Polygon(shell, holes) if len(shell) >= 3 else Polygon()
        polys.append(
            poly.buffer(0.6 / ppm) if len(shell) >= 3 else Point(*shell[0]).buffer(0.6 / ppm)
        )
    return union_all(polys) if polys else Polygon()


def _rigid(fit: Affine) -> bool:
    """A scan is the board turned, moved and maybe flipped, never stretched: a fit that stretches
    or shears more than a scanner's scale error matched stray bright spots, not holes."""
    sv = np.linalg.svd(np.asarray(fit)[:, :2], compute_uv=False)
    return bool(np.all(np.abs(sv - 1.0) < _MAX_STRETCH))


def _three(m: np.ndarray) -> np.ndarray:
    return np.vstack([m, [0.0, 0.0, 1.0]])


def _mils_fit_to_px(a: Affine, ppm: float) -> Affine:
    """A fit onto px_to_mils coordinates (y negated) back to pixel coordinates."""
    return np.asarray(np.diag([ppm, -ppm]) @ a)


def _warp(img: np.ndarray, t: Affine, raster: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    m = (_three(t) @ raster)[:2]
    lid = tuple(int(v) for v in np.median(img[0], axis=0))
    return cv2.warpAffine(
        img, m, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=lid
    )


def _correlate(
    img: np.ndarray,
    template: np.ndarray,
    guesses: list[Affine],
    ppm: float,
    raster: np.ndarray,
    size: tuple[int, int],
) -> Affine:
    """Pick the guess whose warp best matches the template, then refine it with ECC."""
    tgray = gray(template).astype(np.float32)
    best = max(
        (_mils_fit_to_px(g, ppm) for g in guesses),
        key=lambda t: float(
            cv2.matchTemplate(
                gray(_warp(img, t, raster, size)).astype(np.float32), tgray, cv2.TM_CCOEFF_NORMED
            ).max()
        ),
    )
    warp = (_three(best) @ raster)[:2].astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-7)
    try:
        score, warp = cv2.findTransformECC(
            tgray,
            gray(img).astype(np.float32),
            warp,
            cv2.MOTION_AFFINE,
            criteria,
            np.full(img.shape[:2], 255, np.uint8),
            5,
        )
    except cv2.error as exc:
        raise BoardError(f"could not line up a populated scan with its bare scan ({exc})") from exc
    logger.debug("correlation %.3f", score)
    if score < _MIN_CORRELATION:
        raise BoardError(
            f"could not line up a populated scan with its bare scan (match {score:.2f}); "
            "rescan it with the same board the same way up"
        )
    return np.asarray((_three(warp) @ np.linalg.inv(raster))[:2])


def align(scans: ScanSet, cal: Calibration) -> Aligned:
    """Fit every scan onto the backlit frame and resample all five into one raster."""
    ppm = scans.dpi / 1000
    back = scans.images["backlit"]
    height = back.shape[0]
    contour = board_contour(back, "backlit")

    def frame(px: np.ndarray) -> np.ndarray:
        pts = np.asarray(px, float).reshape(-1, 2)
        return np.column_stack(
            [pts[:, 0] / ppm * cal.scale_x, (height - pts[:, 1]) / ppm * cal.scale_y]
        )

    outline = Polygon(frame(contour.reshape(-1, 2))).buffer(0).simplify(1.0)
    if not isinstance(outline, Polygon):
        raise BoardError("backlit: the board outline is not one piece")
    blobs = bright_blobs(back, contour)
    scale = (cal.scale_x + cal.scale_y) / 2
    holes = tuple(
        (float(x), float(y), float(d / ppm * scale))
        for (x, y), d in zip(frame(blobs[:, :2]), blobs[:, 2], strict=True)
    )
    frame_holes = np.array([(x, y) for x, y, _ in holes], float).reshape(-1, 2)
    frame_outline = np.array(outline.exterior.coords, float)

    x0, y0, x1, y1 = outline.bounds
    origin = (x0 - _MARGIN_MILS, y1 + _MARGIN_MILS)
    size = (
        int(np.ceil((x1 - x0 + 2 * _MARGIN_MILS) * ppm)),
        int(np.ceil((y1 - y0 + 2 * _MARGIN_MILS) * ppm)),
    )
    raster = np.array([[1 / ppm, 0, origin[0]], [0, -1 / ppm, origin[1]], [0, 0, 1]])

    transforms: dict[str, Affine] = {
        "backlit": np.array([[ppm / cal.scale_x, 0, 0], [0, -ppm / cal.scale_y, height]])
    }
    images: dict[str, np.ndarray] = {"backlit": _warp(back, transforms["backlit"], raster, size)}
    for name in _ORDER[1:]:
        img = scans.images[name]
        c = board_contour(img, name)
        guesses = rect_guesses(frame_outline, px_to_mils(c.reshape(-1, 2), ppm), "bottom" in name)
        found = bright_blobs(img, c, _REFLECTIVE_HOLE)
        n, fit, rms = 0, guesses[0], 0.0
        if len(found) >= 3:
            try:
                fit, rms, n = fit_points(frame_holes, px_to_mils(found[:, :2], ppm), guesses)
            except BoardError:
                n = 0
        if n >= 4 and rms <= _MAX_RMS and _rigid(fit):  # tented vias hide many holes
            transforms[name] = _mils_fit_to_px(fit, ppm)
            logger.debug("%s: %d holes matched, rms %.2f mil", name, n, rms)
        elif name in ("top", "bottom"):
            bare = images[f"bare_{name}"]
            transforms[name] = _correlate(img, bare, guesses, ppm, raster, size)
            logger.debug("%s: holes hidden (%d matched), aligned by correlation", name, n)
        else:
            raise BoardError(
                f"{name}: only {n} holes line up with the backlit scan (4 needed); check the "
                "board lies flat with the lid closed, so holes show white"
            )
        images[name] = _warp(img, transforms[name], raster, size)
    return Aligned(scans.name, ppm, origin, images, outline, holes, transforms)
