"""Find board outlines and holes in scans, and fit one point set onto another.

Point sets are (N, 2) float arrays in mils with y up. Image pixels convert with
`px_to_mils`, which flips rows so a scan of the top side is a top view.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence

import cv2
import numpy as np

from rea_pcb.model import BoardError

logger = logging.getLogger(__name__)

type Affine = np.ndarray  # 2x3: dst = A[:, :2] @ src + A[:, 2]
_TOLERANCES = (40.0, 12.0, 5.0)  # mils, coarse to fine
_AGREE = 1.5  # mils: pairs farther than this from the consensus fit are dropped


def gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def board_contour(img: np.ndarray, name: str) -> np.ndarray:
    """Largest region that differs from the white lid; refuse a board touching the image edge."""
    lid = np.median(np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]), axis=0)
    diff = np.abs(img.astype(np.int16) - lid.astype(np.int16)).max(axis=2)
    mask = (diff > 40).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise BoardError(f"no board found in {name}")
    cnt = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(cnt)
    if x <= 1 or y <= 1 or x + w >= img.shape[1] - 1 or y + h >= img.shape[0] - 1:
        raise BoardError(f"board touches the image edge in {name}")
    return cnt


def bright_blobs(img: np.ndarray, contour: np.ndarray, thresh: int = 200) -> np.ndarray:
    """Bright spots inside the board contour as (col, row, diameter_px)."""
    _, mask = cv2.threshold(gray(img), thresh, 255, cv2.THRESH_BINARY)
    filled = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(filled, [contour], -1, 255, thickness=cv2.FILLED)
    inside = cv2.erode(filled, np.ones((5, 5), np.uint8))
    _, _, stats, centroids = cv2.connectedComponentsWithStats(cv2.bitwise_and(mask, inside))
    out = [
        (cx, cy, 2 * math.sqrt(stats[i, cv2.CC_STAT_AREA] / math.pi))
        for i, (cx, cy) in enumerate(centroids)
        if i > 0 and stats[i, cv2.CC_STAT_AREA] >= 4
    ]
    return np.array(out, float).reshape(-1, 3)


def px_to_mils(points: np.ndarray, ppm: float) -> np.ndarray:
    """Pixel (col, row) to nominal mils with y up."""
    pts = np.asarray(points, float).reshape(-1, 2)
    return np.column_stack([pts[:, 0] / ppm, -pts[:, 1] / ppm])


def _rect(points: np.ndarray) -> tuple[np.ndarray, float]:
    (cx, cy), _, angle = cv2.minAreaRect(np.asarray(points, np.float32))
    return np.array([cx, cy]), float(angle)


def rect_guesses(src_outline: np.ndarray, dst_outline: np.ndarray, mirror: bool) -> list[Affine]:
    """Candidates mapping one outline's minimum rectangle onto the other's: dst = R F p + t.

    Both signs of the angle difference are tried, each at four quarter turns; the hole fit
    picks the right one, so OpenCV's angle convention does not matter here.
    """
    flip = np.diag([1.0, -1.0]) if mirror else np.eye(2)
    sc, sa = _rect(src_outline @ flip.T)
    dc, da = _rect(dst_outline)
    guesses = []
    for base in (da - sa, sa - da):
        for k in range(4):
            a = math.radians(base + 90 * k)
            r = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            guesses.append(np.column_stack([r @ flip, dc - r @ sc]))
    return guesses


def _solve(src: np.ndarray, dst: np.ndarray) -> Affine:
    ones = np.column_stack([src, np.ones(len(src))])
    sol, *_ = np.linalg.lstsq(ones, dst, rcond=None)
    return np.asarray(sol.T)


def _robust(src: np.ndarray, dst: np.ndarray) -> tuple[Affine, tuple[np.ndarray, np.ndarray]]:
    """Least squares on the pairs that agree: a stray bright spot paired with a hole is dropped."""
    if len(src) >= 4:
        _, inliers = cv2.estimateAffine2D(
            src.astype(np.float32),
            dst.astype(np.float32),
            method=cv2.RANSAC,
            ransacReprojThreshold=_AGREE,
            maxIters=2000,
            confidence=0.999,
        )
        if inliers is not None and int(inliers.sum()) >= 3:
            keep = inliers.ravel().astype(bool)
            src, dst = src[keep], dst[keep]
    return _solve(src, dst), (src, dst)


def fit_points(
    src: np.ndarray, dst: np.ndarray, guesses: Sequence[Affine]
) -> tuple[Affine, float, int]:
    """Refine each guess by nearest-neighbour matching; return (affine, rms mils, matched count)."""
    best: tuple[Affine, float, int] | None = None
    for guess in guesses:
        a = guess
        rms, n = math.inf, 0
        for tol in _TOLERANCES:
            pred = src @ a[:, :2].T + a[:, 2]
            d = np.linalg.norm(pred[:, None, :] - dst[None, :, :], axis=2)
            j = d.argmin(axis=1)
            keep = d[np.arange(len(src)), j] < tol
            if keep.sum() < 3:
                break
            a, used = _robust(src[keep], dst[j[keep]])
            resid = np.linalg.norm(used[0] @ a[:, :2].T + a[:, 2] - used[1], axis=1)
            rms, n = float(np.sqrt(np.mean(resid**2))), len(used[0])
        if n >= 3 and (best is None or (n, -rms) > (best[2], -best[1])):
            best = (a, rms, n)
    if best is None:
        raise BoardError("could not match the holes between scans")
    logger.debug("fit: %d points, rms %.2f mil", best[2], best[1])
    return best
