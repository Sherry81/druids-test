"""Colour helpers: Lab conversion, robust garment colour statistics, CIEDE2000."""

from __future__ import annotations

import numpy as np
from skimage.color import deltaE_ciede2000, lab2rgb, rgb2lab


def to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    return rgb2lab(rgb_u8.astype(np.float32) / 255.0)


def from_lab(lab: np.ndarray) -> np.ndarray:
    return (lab2rgb(lab).clip(0, 1) * 255.0 + 0.5).astype(np.uint8)


def robust_lab_stats(rgb_u8: np.ndarray, mask: np.ndarray) -> dict:
    """Median / IQR of L, a, b over `mask`, ignoring the darkest/brightest 5% (folds, specular)."""
    px = rgb_u8[mask]
    if len(px) == 0:
        return {"median": [0.0, 0.0, 0.0], "p25": [0.0] * 3, "p75": [0.0] * 3, "n": 0}
    lab = to_lab(px[None])[0]
    L = lab[:, 0]
    lo, hi = np.percentile(L, [5, 95])
    sel = (L >= lo) & (L <= hi)
    lab = lab[sel] if sel.sum() > 50 else lab
    return {
        "median": np.median(lab, 0).round(2).tolist(),
        "p25": np.percentile(lab, 25, 0).round(2).tolist(),
        "p75": np.percentile(lab, 75, 0).round(2).tolist(),
        "n": int(len(lab)),
    }


def delta_e(lab1, lab2) -> float:
    return float(deltaE_ciede2000(np.asarray(lab1, float)[None], np.asarray(lab2, float)[None])[0])
