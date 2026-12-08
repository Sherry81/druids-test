"""Automated quality checks -> report metrics, review flags, and a candidate ranking score."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from .colorutil import delta_e, robust_lab_stats
from .composite import overlay
from .masks import FitPlan

# thresholds (tuned on the supplied assets; see WRITEUP.md)
T = {
    "delta_e_review": 8.0,  # median CIEDE2000 product vs rendered garment
    "off_palette_review": 0.04,  # share of garment pixels whose colour is not in the product
    "uncovered_review": 0.02,  # fraction of base garment left visible
    "halo_review": 10.0,  # mean |L*| edge vs interior (straight-alpha colours)
    "residue_review": 0.01,  # fraction of garment pixels that look like plaster/background
    "area_low_review": 0.45,  # garment area / allowed area
    "clipped_review": 0.06,  # fraction of garment boundary sitting on the mask boundary
    "fragments_review": 3,  # extra disconnected garment pieces
}


def _disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def coverage(alpha: np.ndarray, plan: FitPlan) -> float:
    mc = plan.must_cover
    if mc.sum() == 0:
        return 0.0
    return float((mc & (alpha < 0.5)).sum() / mc.sum())


def residue(rgb: np.ndarray, alpha: np.ndarray, base: np.ndarray, base_masks: dict, product_lab) -> float:
    """Fraction of opaque garment pixels whose colour is closer to plaster/background than to the
    product (mannequin residue at neck/cuffs/hems)."""
    from .colorutil import to_lab

    sel = alpha > 0.5
    if sel.sum() == 0:
        return 0.0
    near = cv2.dilate(sel.astype(np.uint8), _disk(20)) > 0
    nong = near & (base_masks["skin"] | base_masks["background"])
    if nong.sum() < 50:
        return 0.0
    lab_ng = np.median(to_lab(base[nong][None])[0], 0)
    lab_px = to_lab(rgb[sel][None])[0]
    w = np.array([0.5, 1, 1])
    d_prod = np.linalg.norm((lab_px - np.array(product_lab)) * w, axis=1)
    d_ng = np.linalg.norm((lab_px - lab_ng) * w, axis=1)
    # only count pixels that are clearly plaster-like AND far from the product colour
    return float(((d_ng < 6) & (d_prod > 14)).mean())


def halo(rgba: np.ndarray) -> float:
    """Edge colour vs nearby interior colour (L*). Light or dark fringes show up as large values."""
    a = rgba[..., 3].astype(np.float32) / 255
    rgb = rgba[..., :3]
    edge = (a > 0.05) & (a < 0.95)
    if edge.sum() < 20:
        return 0.0
    L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32) * (100 / 255)
    inner = (a >= 0.999).astype(np.float32)
    k = (0, 0)
    num = cv2.GaussianBlur(L * inner, k, 3)
    den = cv2.GaussianBlur(inner, k, 3) + 1e-6
    ref = num / den
    valid = edge & (den > 0.05)
    if valid.sum() == 0:
        return 0.0
    return float(np.abs(L[valid] - ref[valid]).mean())


def clipped_fraction(alpha: np.ndarray, plan: FitPlan) -> float:
    """Share of the garment outline that coincides with the allowed-region boundary (a hard, mask-made
    edge such as a cropped hem or sleeve) rather than the garment's own silhouette."""
    g = (alpha > 0.5).astype(np.uint8)
    outline = cv2.morphologyEx(g, cv2.MORPH_GRADIENT, _disk(1)) > 0
    if outline.sum() == 0:
        return 0.0
    allowed = cv2.dilate(plan.agnostic.astype(np.uint8), _disk(4))
    allowed_edge = cv2.morphologyEx(allowed, cv2.MORPH_GRADIENT, _disk(2)) > 0
    # ignore where the allowed region legitimately ends at protected skin (cuffs on wrists, etc.)
    return float((outline & allowed_edge).sum() / outline.sum())


def fragments(alpha: np.ndarray) -> int:
    n, _, st, _ = cv2.connectedComponentsWithStats((alpha > 0.5).astype(np.uint8), 8)
    if n <= 2:
        return 0
    big = st[1:, cv2.CC_STAT_AREA].max()
    return int((st[1:, cv2.CC_STAT_AREA] >= 0.002 * big).sum() - 1)


def candidate_metrics(gen_rgb: np.ndarray, alpha: np.ndarray, plan: FitPlan, base: np.ndarray,
                      base_masks: dict, product_lab_median, palette: np.ndarray | None = None) -> dict:
    from .matting import off_palette_fraction

    sel = alpha >= 0.99
    lab = robust_lab_stats(gen_rgb, sel)["median"] if sel.sum() > 100 else [0, 0, 0]
    allowed = plan.agnostic.sum()
    m = {
        "delta_e": round(delta_e(lab, product_lab_median), 2),
        "off_palette": round(off_palette_fraction(gen_rgb, sel, palette), 4) if palette is not None else 0.0,
        "garment_lab_median": [round(v, 2) for v in lab],
        "uncovered_base": round(coverage(alpha, plan), 4),
        "residue": round(residue(gen_rgb, alpha, base, base_masks, product_lab_median), 4),
        "area_ratio": round(float((alpha > 0.5).sum() / max(1, allowed)), 3),
        "clipped": round(clipped_fraction(alpha, plan), 4),
        "fragments": fragments(alpha),
    }
    return m


def candidate_score(m: dict) -> float:
    """Lower is better. Weighted toward colour fidelity and full coverage of the base garment."""
    return (
        m["delta_e"] * 1.0
        + m.get("off_palette", 0.0) * 200  # invented colours/parts (e.g. an undershirt) hurt fidelity
        + m["uncovered_base"] * 300
        + m["residue"] * 400
        + max(0.0, 0.6 - m["area_ratio"]) * 40
        + m["clipped"] * 40
        + m["fragments"] * 2
    )


def final_checks(base_img: Image.Image, man: Image.Image, trans: Image.Image, shade: np.ndarray | None) -> dict:
    base = np.asarray(base_img.convert("RGB"))
    rgba = np.asarray(trans)
    mo = np.asarray(man)
    a = rgba[..., 3]
    opaque = a == 255
    over = np.asarray(overlay(base_img, trans))
    diff = np.abs(over.astype(int) - mo.astype(int)).max(2)
    no_shadow = np.ones_like(opaque) if shade is None else shade >= 0.999
    return {
        "canvas_size": list(base_img.size),
        "mannequin_size": list(man.size),
        "transparent_size": list(trans.size),
        "sizes_match": base_img.size == man.size == trans.size,
        "transparent_mode": trans.mode,
        "opaque_pixels": int(opaque.sum()),
        "opaque_pixels_identical": bool((mo[opaque] == rgba[..., :3][opaque]).all()),
        "overlay_on_base_max_diff_excl_shadow": int(diff[no_shadow].max()) if no_shadow.any() else 0,
        "overlay_on_base_max_diff_opaque": int(diff[opaque].max()) if opaque.any() else 0,
        "background_alpha_zero_px": int((a == 0).sum()),
        "halo_L": round(halo(rgba), 2),
    }


def review_flags(m: dict, final: dict) -> list[str]:
    f = []
    if m["delta_e"] > T["delta_e_review"]:
        f.append(f"fidelity:colour_shift(dE={m['delta_e']})")
    if m.get("off_palette", 0.0) > T["off_palette_review"]:
        f.append(f"fidelity:colours_not_in_product({m['off_palette']:.1%})")
    if m["uncovered_base"] > T["uncovered_review"]:
        f.append(f"fit:base_garment_visible({m['uncovered_base']:.1%})")
    if m["residue"] > T["residue_review"]:
        f.append(f"alpha:mannequin_residue({m['residue']:.1%})")
    if m["area_ratio"] < T["area_low_review"]:
        f.append(f"fit:garment_smaller_than_expected(area={m['area_ratio']})")
    if m["clipped"] > T["clipped_review"]:
        f.append(f"fit:edge_clipped_by_mask({m['clipped']:.1%})")
    if m["fragments"] > T["fragments_review"]:
        f.append(f"alpha:fragmented({m['fragments']})")
    if final["halo_L"] > T["halo_review"]:
        f.append(f"alpha:halo(L={final['halo_L']})")
    if not final["sizes_match"]:
        f.append("alignment:size_mismatch")
    if not final["opaque_pixels_identical"]:
        f.append("alignment:opaque_pixels_differ")
    if final["overlay_on_base_max_diff_excl_shadow"] > 1:
        f.append("alignment:overlay_mismatch")
    return f
