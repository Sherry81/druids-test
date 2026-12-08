"""Build the two deliverables from (alpha, foreground) so they align by construction.

transparent = RGBA(F, A)                      (straight alpha, decontaminated edge colours)
mannequin   = F*A + base'*(1-A)               (base' = base with optional contact shadow)

With A == 255 the mannequin pixel is F exactly, so opaque garment pixels match bit-for-bit, and the
canvas is the reference's own size and coordinates.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from .colorutil import from_lab, robust_lab_stats, to_lab


def color_correct(fg: np.ndarray, alpha: np.ndarray, target_lab_median, strength: float = 0.75,
                  max_shift=(8.0, 6.0, 6.0)) -> tuple[np.ndarray, dict]:
    """Shift the garment's median Lab toward the product's, clamped so shading/texture survive."""
    sel = alpha >= 1.0
    if sel.sum() < 100:
        return fg, {"applied": False}
    cur = robust_lab_stats(fg.clip(0, 255).astype(np.uint8), sel)["median"]
    delta = (np.array(target_lab_median) - np.array(cur)) * strength
    delta = np.clip(delta, -np.array(max_shift), np.array(max_shift))
    if np.linalg.norm(delta) < 1.0:
        return fg, {"applied": False, "delta_lab": delta.round(2).tolist()}
    m = alpha > 0
    px = fg[m].clip(0, 255).astype(np.uint8)[None]
    lab = to_lab(px)[0] + delta
    lab[:, 0] = lab[:, 0].clip(0, 100)
    out = fg.copy()
    out[m] = from_lab(lab[None])[0].astype(np.float32)
    return out, {"applied": True, "delta_lab": delta.round(2).tolist()}


def contact_shadow(gen: np.ndarray, base: np.ndarray, alpha: np.ndarray, allowed: np.ndarray,
                   band: int = 22, max_dark: float = 0.35) -> np.ndarray:
    """Multiplicative shading map (<=1) carried over from the render onto the base just outside the
    garment (e.g. under sleeve hems and shorts hems). Never touches opaque garment pixels."""
    lum_g = cv2.cvtColor(gen, cv2.COLOR_RGB2GRAY).astype(np.float32) + 1
    lum_b = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY).astype(np.float32) + 1
    ratio = cv2.GaussianBlur(lum_g / lum_b, (0, 0), 2.0)
    ratio = np.clip(ratio, 1 - max_dark, 1.0)
    garment = (alpha > 0.5).astype(np.uint8)
    dist = cv2.distanceTransform(1 - garment, cv2.DIST_L2, 5)
    fade = np.clip(1 - dist / band, 0, 1)
    zone = allowed & (alpha < 1.0) & (dist <= band)
    s = np.ones_like(ratio)
    s[zone] = 1 - (1 - ratio[zone]) * fade[zone]
    return s


def build_outputs(base: np.ndarray, alpha: np.ndarray, fg: np.ndarray,
                  shade: np.ndarray | None = None) -> tuple[Image.Image, Image.Image, dict]:
    a8 = np.round(np.clip(alpha, 0, 1) * 255).astype(np.uint8)
    f8 = np.round(np.clip(fg, 0, 255)).astype(np.uint8)
    f8[a8 == 0] = 0  # fully transparent pixels carry no colour
    rgba = np.dstack([f8, a8])

    a = a8.astype(np.float32)[..., None] / 255.0
    b = base.astype(np.float32)
    if shade is not None:
        b = b * shade[..., None]
    comp = f8.astype(np.float32) * a + b * (1 - a)
    man = np.round(comp).clip(0, 255).astype(np.uint8)
    opaque = a8 == 255
    man[opaque] = f8[opaque]  # explicit: identical bits, no float round-trip
    info = {"opaque_px": int(opaque.sum()), "semi_px": int(((a8 > 0) & (a8 < 255)).sum()),
            "shadow_px": int((shade < 0.999).sum()) if shade is not None else 0}
    return Image.fromarray(man, "RGB"), Image.fromarray(rgba, "RGBA"), info


def overlay(base: Image.Image, layer: Image.Image) -> Image.Image:
    """Standard 'over' composite at identical canvas coordinates (no resize / offset)."""
    if base.size != layer.size:
        raise ValueError(f"size mismatch {base.size} vs {layer.size}")
    return Image.alpha_composite(base.convert("RGBA"), layer.convert("RGBA")).convert("RGB")
