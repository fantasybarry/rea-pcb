"""scan_report.json and one picture per flag, for the person answering them."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from rea_pcb.scan.align import to_px
from rea_pcb.scan.assemble import Observation, ScanResult

logger = logging.getLogger(__name__)

_MARGIN_MILS = 80.0


def _picture(obs: Observation, box: tuple[float, float, float, float]) -> np.ndarray:
    """Both populated sides around the box (frame view), with the box drawn in red."""
    a = obs.aligned
    x0, y0, x1, y1 = box
    c0, r0 = to_px(a, x0 - _MARGIN_MILS, y1 + _MARGIN_MILS)
    c1, r1 = to_px(a, x1 + _MARGIN_MILS, y0 - _MARGIN_MILS)
    b0, t0 = to_px(a, x0, y1)
    b1, t1 = to_px(a, x1, y0)
    h, w = a.images["top"].shape[:2]
    rows, cols = slice(max(r0, 0), min(r1, h)), slice(max(c0, 0), min(c1, w))
    tiles = []
    for side in ("top", "bottom"):
        tile = np.ascontiguousarray(a.images[side][rows, cols])
        cv2.rectangle(
            tile,
            (b0 - cols.start, t0 - rows.start),
            (b1 - cols.start, t1 - rows.start),
            (255, 0, 0),
            2,
        )
        tiles.append(tile)
    return np.hstack(tiles)


def write_scan_report(obs: Observation, result: ScanResult, out: Path, seconds: float) -> Path:
    """Write out/scan_report.json and out/flags/<id>.png; return the report path."""
    out = Path(out)
    pictures = out / "flags"
    pictures.mkdir(parents=True, exist_ok=True)
    for old in pictures.glob("*.png"):  # pictures of flags from an earlier run
        old.unlink()
    for flag in result.flags:
        image = _picture(obs, flag.box)
        cv2.imwrite(str(pictures / f"{flag.id}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    report = {
        "flags": [asdict(f) for f in result.flags],
        "assigned": list(result.assigned),
        "unmeasured": list(result.unmeasured),
        "person_tasks": len(result.flags),
        "seconds": round(seconds, 2),
        "altium_verified": False,
    }
    path = out / "scan_report.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.debug("wrote %s and %d pictures", path, len(result.flags))
    return path
