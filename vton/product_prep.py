"""Product photo preparation: background removal, shape analysis, model-ready garment image."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from .categories import Category
from .colorutil import robust_lab_stats


@dataclass
class PreparedProduct:
    rgb: np.ndarray  # original RGB (HxWx3 uint8)
    mask: np.ndarray  # bool garment mask in original coordinates
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 (exclusive)
    shape: dict  # measurements used for fit (ratios are scale-free)
    lab_stats: dict
    flags: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def cutout(self, bg=(255, 255, 255)) -> Image.Image:
        """Garment on a flat background, cropped to its bbox."""
        x0, y0, x1, y1 = self.bbox
        rgb = self.rgb[y0:y1, x0:x1].astype(np.float32)
        a = self.soft_alpha[y0:y1, x0:x1, None]
        out = rgb * a + np.array(bg, np.float32) * (1 - a)
        return Image.fromarray(out.clip(0, 255).astype(np.uint8))

    @property
    def soft_alpha(self) -> np.ndarray:
        if not hasattr(self, "_soft"):
            m = self.mask.astype(np.float32)
            self._soft = cv2.GaussianBlur(m, (0, 0), 0.8)
        return self._soft

    def model_input(self, size=(768, 1024), margin=0.06, bg=(255, 255, 255)) -> Image.Image:
        """Garment centred on white with a small margin, letterboxed to `size` (W, H)."""
        cut = self.cutout(bg)
        W, H = size
        s = min(W * (1 - 2 * margin) / cut.width, H * (1 - 2 * margin) / cut.height)
        cw, ch = max(1, round(cut.width * s)), max(1, round(cut.height * s))
        canvas = Image.new("RGB", size, bg)
        canvas.paste(cut.resize((cw, ch), Image.LANCZOS), ((W - cw) // 2, (H - ch) // 2))
        return canvas


def _border_bg(rgb: np.ndarray, b: int = 6) -> tuple[np.ndarray, float]:
    f = rgb.astype(np.float32)
    border = np.concatenate(
        [f[:b].reshape(-1, 3), f[-b:].reshape(-1, 3), f[:, :b].reshape(-1, 3), f[:, -b:].reshape(-1, 3)]
    )
    return np.median(border, 0), float(border.std(0).mean())


def segment_product(rgb: np.ndarray) -> tuple[np.ndarray, dict]:
    """Garment mask for a studio flat-lay. Colour distance seeds + GrabCut; drop shadows are
    rejected because they keep the background's chromaticity."""
    H, W, _ = rgb.shape
    bg, bg_std = _border_bg(rgb)
    f = rgb.astype(np.float32)
    dist = np.linalg.norm(f - bg, axis=2)
    chroma = f / (f.sum(2, keepdims=True) + 1e-6)
    chroma_d = np.linalg.norm(chroma - bg / bg.sum(), axis=2) * 1000
    lum_ratio = f.mean(2) / max(bg.mean(), 1)
    # shadow-like: background chroma, moderately darker
    shadowish = (chroma_d < 3.0) & (lum_ratio > 0.72) & (lum_ratio < 1.0)

    noise = max(3.0, 3 * bg_std)
    gc = np.full((H, W), cv2.GC_PR_BGD, np.uint8)
    gc[dist > noise * 2.5] = cv2.GC_PR_FGD
    sure_fg = (dist > 40) & ~shadowish
    sure_fg = cv2.erode(sure_fg.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    gc[sure_fg] = cv2.GC_FGD
    gc[dist < noise] = cv2.GC_BGD
    gc[:3], gc[-3:], gc[:, :3], gc[:, -3:] = cv2.GC_BGD, cv2.GC_BGD, cv2.GC_BGD, cv2.GC_BGD
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    try:
        cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), gc, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        pass  # degenerate seeds (e.g. near-invisible garment); fall back to the threshold mask
    m = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        big = 1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1]
        keep = [k for k in big if stats[k, cv2.CC_STAT_AREA] >= 0.02 * stats[big[0], cv2.CC_STAT_AREA]]
        m = np.isin(lab, keep)
    else:
        m = m.astype(bool)
    # fill interior holes (e.g. dark-on-dark folds) but keep real openings connected to border
    inv = (~m).astype(np.uint8)
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(inv, 4)
    border = set(np.unique(np.concatenate([lab2[0], lab2[-1], lab2[:, 0], lab2[:, -1]])))
    for k in range(1, n2):
        if k not in border and st2[k, cv2.CC_STAT_AREA] < 0.01 * H * W:
            m[lab2 == k] = True

    # confidence: how far the garment edge band sits from the background colour
    edge = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    inner = cv2.erode(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    inner_ring = inner & ~cv2.erode(m.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    contrast = float(np.median(dist[inner_ring])) if inner_ring.any() else 0.0
    info = {
        "bg_rgb": [round(float(v), 1) for v in bg],
        "bg_std": round(bg_std, 2),
        "edge_contrast": round(contrast, 1),
        "coverage": round(float(m.mean()), 4),
        "edge_px": int(edge.sum()),
    }
    return m, info


def _runs(row: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
    return list(zip(np.nonzero(d == 1)[0].tolist(), np.nonzero(d == -1)[0].tolist()))


def measure_shape(mask: np.ndarray, region: str) -> dict:
    """Scale-free measurements of the flat-lay silhouette used to size the fit mask."""
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = y1 - y0, x1 - x0
    widths = np.array([mask[y, x0:x1].sum() for y in range(y0, y1)])
    out: dict = {"height": int(h), "width": int(w), "aspect": round(h / w, 3)}
    if region == "upper":
        # body width: median width over the lower body (excluding long sleeves via central run)
        cx = (x0 + x1) / 2
        body_w = []
        for y in range(int(y0 + 0.65 * h), int(y0 + 0.92 * h)):
            runs = [(s, e) for s, e in _runs(mask[y]) if s <= cx <= e]
            if runs:
                body_w.append(runs[0][1] - runs[0][0])
        lower_w = float(np.median(body_w)) if body_w else float(w)
        # Long sleeves lie alongside the body on a flat-lay, so the lower silhouette is nearly as
        # wide as the full span; short sleeves stick out above a much narrower body.
        long_sleeve = lower_w / w > 0.85
        # sleeves alongside the body add ~1/3 to the flat width
        bw = 0.66 * w if long_sleeve else lower_w
        out["body_width"] = int(bw)
        out["length_to_body_width"] = round(h / bw, 3)
        out["lower_to_span"] = round(lower_w / w, 3)
        out["sleeve_guess"] = "long" if long_sleeve else "short"
    elif region == "lower":
        # just below the waistband top edge (which can be curved / gathered)
        waist_w = float(np.median(widths[int(0.05 * h): max(int(0.05 * h) + 3, int(0.10 * h))]))
        out["waist_width"] = int(waist_w)
        out["length_to_waist"] = round(h / waist_w, 3)
        # where the legs split (crotch) as fraction of height
        split = None
        for i, y in enumerate(range(y0, y1)):
            if len([r for r in _runs(mask[y]) if r[1] - r[0] > 6]) >= 2 and i > 0.15 * h:
                split = i / h
                break
        out["crotch_frac"] = round(split, 3) if split else None
        hem_w = float(np.median(widths[-max(3, int(0.04 * h)):]))
        out["hem_to_waist"] = round(hem_w / waist_w, 3)
        out["length_guess"] = "long" if out["length_to_waist"] > 2.0 else "short"
    return out


def prepare_product(rgb_image: Image.Image, category: Category) -> PreparedProduct:
    rgb = np.asarray(rgb_image.convert("RGB"))
    mask, info = segment_product(rgb)
    flags: list[str] = []
    if mask.sum() < 0.03 * mask.size:
        flags.append("product:garment_too_small_or_not_found")
    if info["edge_contrast"] < 18:
        flags.append("product:low_contrast_with_background")
    if info["bg_std"] > 8:
        flags.append("product:busy_background")
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        from .errors import InvalidInputError

        raise InvalidInputError("No garment could be separated from the product photo background")
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    H, W = mask.shape
    if bbox[0] <= 1 or bbox[1] <= 1 or bbox[2] >= W - 1 or bbox[3] >= H - 1:
        flags.append("product:garment_cropped_by_frame")
    shape = measure_shape(mask, category.region) if category.region in ("upper", "lower") else {}
    lab = robust_lab_stats(rgb, cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    return PreparedProduct(rgb, mask, bbox, shape, lab, flags, {"segmentation": info})
