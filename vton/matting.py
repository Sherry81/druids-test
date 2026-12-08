"""Garment extraction from a generated try-on render: hard segmentation -> soft alpha -> clean colours.

Signals fused into a garment probability (inside the region the model was allowed to repaint):
  1. semantic clothes parser (optional, SegFormer)
  2. colour likelihood: distance to product colour clusters vs mannequin/background clusters (Lab)
  3. change vs the untouched base mannequin (the base garment area must be covered -> strong prior)
The fused map seeds GrabCut (colour models re-learned on the render itself), then closed-form matting
on a thin trimap band gives sub-pixel edges, and ML foreground estimation removes the colour of
whatever was behind the edge (no light/dark halos).
"""

from __future__ import annotations

import cv2
import numpy as np
from pymatting import estimate_alpha_cf, estimate_foreground_ml

from . import parsing
from .colorutil import to_lab
from .masks import FitPlan


def _disk(r):
    r = max(1, int(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _bbox(m: np.ndarray, pad: int, shape) -> tuple[slice, slice]:
    ys, xs = np.nonzero(m)
    H, W = shape[:2]
    return (slice(max(0, ys.min() - pad), min(H, ys.max() + pad + 1)),
            slice(max(0, xs.min() - pad), min(W, xs.max() + pad + 1)))


def _kmeans_lab(lab_px: np.ndarray, k: int) -> np.ndarray:
    if len(lab_px) > 30000:
        lab_px = lab_px[np.random.default_rng(0).choice(len(lab_px), 30000, replace=False)]
    k = min(k, max(1, len(lab_px) // 50))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    cv2.setRNGSeed(0)
    _, _, centers = cv2.kmeans(lab_px.astype(np.float32), k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    return centers


def _min_dist(lab: np.ndarray, centers: np.ndarray) -> np.ndarray:
    w = np.array([0.5, 1.0, 1.0], np.float32)  # luminance varies with shading; chroma is more stable
    d = np.stack([np.linalg.norm((lab - c) * w, axis=-1) for c in centers], 0)
    return d.min(0)


def _remove_small(m: np.ndarray, frac: float) -> np.ndarray:
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    if n <= 1:
        return m.astype(bool)
    big = st[1:, cv2.CC_STAT_AREA].max()
    keep = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= frac * big]
    return np.isin(lab, keep)


def _fill_small_holes(m: np.ndarray, max_area: int) -> np.ndarray:
    inv = (~m).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, 4)
    out = m.copy()
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] <= max_area:
            out[lab == k] = True
    return out


def garment_probability(gen: np.ndarray, base: np.ndarray, plan: FitPlan, product_rgb: np.ndarray,
                        product_mask: np.ndarray, base_masks: dict, use_parser: bool = True,
                        p_parse_full: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """`p_parse_full` (optional): parser output computed by the caller on a full-body view and mapped
    into `gen` coordinates. The parser needs body context: on a legs-only crop it confuses light
    garments with plaster, on the full figure it is confident."""
    H, W = gen.shape[:2]
    region = cv2.dilate(plan.agnostic.astype(np.uint8), _disk(4)) > 0
    ys, xs = _bbox(region, 30, gen.shape)
    g, b = gen[ys, xs], base[ys, xs]
    R = region[ys, xs]
    lab_g = to_lab(g).astype(np.float32)

    # colour model
    prod_px = to_lab(product_rgb[cv2.erode(product_mask.astype(np.uint8), _disk(3)) > 0][None])[0]
    c_fg = _kmeans_lab(prod_px, 6)
    near = cv2.dilate(R.astype(np.uint8), _disk(25)) > 0
    nong = near & (base_masks["skin"][ys, xs] | base_masks["background"][ys, xs])
    c_bg = _kmeans_lab(to_lab(b[nong][None])[0], 6)
    dg, dn = _min_dist(lab_g, c_fg), _min_dist(lab_g, c_bg)
    p_col = 1 / (1 + np.exp(-(dn - dg) / 4.0))

    # change vs base
    diff = cv2.GaussianBlur(np.linalg.norm(g.astype(np.float32) - b.astype(np.float32), axis=2), (0, 0), 1.5)
    cover = plan.must_cover[ys, xs]

    info = {"parser": False}
    p_parse = None
    if p_parse_full is not None:
        p_parse = p_parse_full[ys, xs]
        info["parser"] = True
    elif use_parser and parsing.available():
        try:
            p_parse = parsing.garment_probability(g, plan.region)
            info["parser"] = True
        except Exception as e:  # network/model failure -> degrade gracefully, flagged upstream
            info["parser_error"] = str(e)[:200]

    # How distinguishable is the product colour from plaster/background? (e.g. stone chino vs
    # plaster thigh is ~5 dE: colour must then carry almost no weight.)
    sep = float(min(np.linalg.norm((cf - cb) * np.array([0.5, 1, 1])) for cf in c_fg for cb in c_bg))
    info["colour_separability"] = round(sep, 2)
    if p_parse is not None:
        w_col = float(np.clip((sep - 5) / 40, 0.05, 0.3))
        p = (0.9 - w_col) * p_parse + w_col * p_col + 0.1 * cover
        not_garment = p_parse < 0.3
    else:
        w_col = 0.75
        p = 0.75 * p_col + 0.25 * cover
        not_garment = p_col < 0.5
    info["colour_weight"] = round(w_col, 3)
    # base garment area that visibly changed is almost certainly new garment
    p = np.where(cover & (diff > 30) & ~not_garment, np.maximum(p, 0.9), p)
    # unchanged mannequin/background pixels are not garment -- only when the semantic/colour cue
    # agrees (a garment the colour of plaster also leaves the pixel nearly "unchanged")
    p = np.where(~cover & (diff < 5) & not_garment, np.minimum(p, 0.1), p)
    p[~R] = 0.0
    full = np.zeros((H, W), np.float32)
    full[ys, xs] = p
    full[plan.protect] = 0.0
    info["bbox"] = [xs.start, ys.start, xs.stop, ys.stop]
    return full, info


def segment(gen: np.ndarray, p: np.ndarray, plan: FitPlan) -> np.ndarray:
    """GrabCut seeded by the fused probability map. Returns a hard bool mask."""
    region = cv2.dilate(plan.agnostic.astype(np.uint8), _disk(4)) > 0
    ys, xs = _bbox(region, 30, gen.shape)
    pp = p[ys, xs]
    gc = np.full(pp.shape, cv2.GC_BGD, np.uint8)
    gc[pp > 0.15] = cv2.GC_PR_BGD
    gc[pp > 0.5] = cv2.GC_PR_FGD
    sure = cv2.erode((pp > 0.8).astype(np.uint8), _disk(3)) > 0
    gc[sure] = cv2.GC_FGD
    sure_bg = cv2.erode((pp < 0.08).astype(np.uint8), _disk(3)) > 0
    gc[sure_bg] = cv2.GC_BGD
    if (gc == cv2.GC_FGD).sum() > 50 and ((gc == cv2.GC_BGD) | (gc == cv2.GC_PR_BGD)).sum() > 50:
        bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
        try:
            cv2.grabCut(cv2.cvtColor(np.ascontiguousarray(gen[ys, xs]), cv2.COLOR_RGB2BGR), gc, None, bgd, fgd, 4,
                        cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            pass
    m = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, _disk(1)) > 0
    m = _remove_small(m, 0.01)
    m = _fill_small_holes(m, 120)  # pin-holes only; real openings are far larger
    full = np.zeros(p.shape, bool)
    full[ys, xs] = m
    full &= ~plan.protect
    return full


def cover_base(gen: np.ndarray, hard: np.ndarray, plan: FitPlan, max_dist: int = 26) -> tuple[np.ndarray, np.ndarray, dict]:
    """Close thin gaps where the render's silhouette is slightly narrower than the base garment.

    The mannequin output is base + garment layer, so any base-garment pixel the new garment does not
    cover would show through (e.g. a sliver of grey tee on the shoulder). Slivers within `max_dist`
    px of the garment edge are filled with the garment's own texture, mirrored across the nearest
    edge, and added to the garment. Openings (necklines, plackets) are never filled; wider gaps are
    left for QA to flag.
    """
    from scipy.ndimage import distance_transform_edt

    exposed = plan.must_cover & ~hard
    if plan.opening_zone is not None:
        exposed &= ~plan.opening_zone
    if exposed.sum() == 0 or hard.sum() == 0:
        return gen, hard, {"filled_px": 0}
    dist = cv2.distanceTransform((~hard).astype(np.uint8), cv2.DIST_L2, 5)
    fill = exposed & (dist <= max_dist)
    # only slivers attached to the garment edge
    n, lab = cv2.connectedComponents(fill.astype(np.uint8), connectivity=8)
    edge_ring = cv2.dilate(hard.astype(np.uint8), _disk(2)) > 0
    keep = np.zeros_like(fill)
    for k in range(1, n):
        comp = lab == k
        if (comp & edge_ring).any():
            keep |= comp
    fill = keep
    if fill.sum() == 0:
        return gen, hard, {"filled_px": 0}

    # Source = garment interior, away from the render's own anti-aliased edge (which is blended with
    # the light background and would otherwise remain as a light line inside the garment).
    src = cv2.erode(hard.astype(np.uint8), _disk(5)) > 0
    if src.sum() < 100:
        src = hard
    region = fill | (hard & ~src & (cv2.dilate(fill.astype(np.uint8), _disk(6)) > 0))

    f = gen.astype(np.float32)
    # low frequency: normalized convolution of garment-only pixels (smooth colour/shading extrapolation,
    # no background contamination, no copied seams)
    s = src.astype(np.float32)
    sig = max(6.0, max_dist / 2.0)
    num = cv2.GaussianBlur(f * s[..., None], (0, 0), sig)
    den = cv2.GaussianBlur(s, (0, 0), sig)[..., None]
    low = num / np.maximum(den, 1e-4)
    # high frequency (fabric texture only) borrowed from mirrored interior positions
    hp = f - cv2.GaussianBlur(f, (0, 0), 1.5)
    _, (iy, ix) = distance_transform_edt(~src, return_indices=True)
    fy, fx = np.nonzero(region)
    qy, qx = iy[fy, fx], ix[fy, fx]
    ry = np.clip(2 * qy - fy, 0, gen.shape[0] - 1)
    rx = np.clip(2 * qx - fx, 0, gen.shape[1] - 1)
    ok = src[ry, rx]
    sy, sx = np.where(ok, ry, qy), np.where(ok, rx, qx)
    out = gen.copy()
    out[fy, fx] = np.clip(low[fy, fx] + hp[sy, sx], 0, 255).astype(np.uint8)
    new_hard = hard | fill
    new_hard = cv2.morphologyEx(new_hard.astype(np.uint8), cv2.MORPH_CLOSE, _disk(2)) > 0
    new_hard &= ~plan.protect
    return out, new_hard, {"filled_px": int(fill.sum()), "left_exposed_px": int((exposed & ~fill).sum())}


def matte(gen: np.ndarray, hard: np.ndarray, plan: FitPlan, band: int = 3) -> tuple[np.ndarray, np.ndarray, dict]:
    """Closed-form matting on a thin trimap band around `hard`, then foreground colour estimation.

    Returns alpha (float32 0..1) and foreground RGB (float32 0..255), both full canvas.
    """
    H, W = hard.shape
    if hard.sum() == 0:
        return np.zeros((H, W), np.float32), gen.astype(np.float32), {"empty": True}
    ys, xs = _bbox(hard, band * 4 + 8, hard.shape)
    h = hard[ys, xs].astype(np.uint8)
    fg = cv2.erode(h, _disk(band)) > 0
    bg = cv2.dilate(h, _disk(band)) == 0
    tri = np.full(h.shape, 0.5, np.float64)
    tri[fg] = 1.0
    tri[bg] = 0.0
    img = gen[ys, xs].astype(np.float64) / 255.0
    try:
        a = estimate_alpha_cf(img, tri, laplacian_kwargs={"epsilon": 1e-6}, cg_kwargs={"maxiter": 2000})
    except Exception:
        a = cv2.GaussianBlur(h.astype(np.float64), (0, 0), 0.7)
    a = np.clip(a, 0, 1)
    # never let matting grow outside the band or into protected areas
    a[bg] = 0.0
    a[fg] = 1.0
    a[plan.protect[ys, xs]] = 0.0
    a[a < 0.02] = 0.0
    a[a > 0.98] = 1.0
    f = estimate_foreground_ml(img, a, regularization=1e-5, n_big_iterations=4, n_small_iterations=1)
    alpha = np.zeros((H, W), np.float32)
    fgc = gen.astype(np.float32).copy()
    alpha[ys, xs] = a.astype(np.float32)
    fgc[ys, xs] = (np.clip(f, 0, 1) * 255).astype(np.float32)
    opaque = alpha >= 1.0
    fgc[opaque] = gen[opaque].astype(np.float32)  # interior keeps the render's exact pixels
    return alpha, fgc, {"band": band, "semi_px": int(((alpha > 0) & (alpha < 1)).sum())}
