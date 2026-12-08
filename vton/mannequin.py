"""Mannequin registry: reference image + cached masks and body landmarks.

Each mannequin lives in `mannequins/<id>/`:
    reference.png      the untouched reference (output canvas is always this exact size)
    meta.json          size, sha256, landmarks, mask stats
    masks/*.png        body, background, base_top, base_bottom, skin (0/255)
    debug.png          visual overlay of masks + landmarks for human checking

Masks are built once with classical CV (the references are studio renders on a flat background,
which makes colour-distance + GrabCut far more precise than a generic matting model), then cached.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .errors import MannequinNotFoundError
from .io_validate import load_image

REPO_ROOT = Path(__file__).resolve().parent.parent
MANNEQUIN_DIR = REPO_ROOT / "mannequins"
MASK_NAMES = ("body", "background", "base_top", "base_bottom", "skin")
CACHE_VERSION = 3


@dataclass
class Mannequin:
    id: str
    root: Path
    image: Image.Image  # RGB reference
    masks: dict[str, np.ndarray]  # bool HxW
    landmarks: dict
    meta: dict = field(default_factory=dict)

    @property
    def size(self) -> tuple[int, int]:
        return self.image.size  # (W, H)

    @property
    def array(self) -> np.ndarray:
        return np.asarray(self.image)

    @property
    def base_garments(self) -> np.ndarray:
        return self.masks["base_top"] | self.masks["base_bottom"]


# --------------------------------------------------------------------------- registry


def list_mannequins(root: Path = MANNEQUIN_DIR) -> list[str]:
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if (p / "reference.png").exists())


def load_mannequin(mannequin_id: str, root: Path = MANNEQUIN_DIR, *, rebuild: bool = False) -> Mannequin:
    d = root / mannequin_id
    ref = d / "reference.png"
    if not ref.exists():
        avail = ", ".join(list_mannequins(root)) or "(none registered)"
        raise MannequinNotFoundError(
            f"Mannequin '{mannequin_id}' not found. Available: {avail}. "
            "Register one with `vton mannequin add <image> --id <id>`"
        )
    meta_p = d / "meta.json"
    sha = _sha256(ref)
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    stale = (
        rebuild
        or meta.get("sha256") != sha
        or meta.get("cache_version") != CACHE_VERSION
        or not all((d / "masks" / f"{n}.png").exists() for n in MASK_NAMES)
    )
    if stale:
        build_cache(d)
        meta = json.loads(meta_p.read_text())

    image = Image.open(ref).convert("RGB")
    masks = {n: np.asarray(Image.open(d / "masks" / f"{n}.png")) > 127 for n in MASK_NAMES}
    return Mannequin(mannequin_id, d, image, masks, meta["landmarks"], meta)


def add_mannequin(image_path: str | Path, mannequin_id: str, root: Path = MANNEQUIN_DIR) -> Mannequin:
    li = load_image(image_path, role="mannequin")
    d = root / mannequin_id
    d.mkdir(parents=True, exist_ok=True)
    src = Path(image_path)
    if src.suffix.lower() == ".png" and li.image.mode == "RGB" and not li.had_alpha:
        shutil.copyfile(src, d / "reference.png")  # keep bytes identical
    else:
        li.image.convert("RGB").save(d / "reference.png")
    return load_mannequin(mannequin_id, root, rebuild=True)


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- mask building


def _largest_component(m: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    if n <= 1:
        return m.astype(bool)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return lab == k


def _fill_holes(m: np.ndarray, max_area: int | None = None) -> np.ndarray:
    """Fill holes not connected to the image border (optionally only holes up to `max_area`)."""
    inv = (~m).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
    out = m.copy()
    for k in range(1, n):
        if k not in border and (max_area is None or stats[k, cv2.CC_STAT_AREA] <= max_area):
            out[lab == k] = True
    return out


def _remove_small(m: np.ndarray, min_area: int) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    out = np.zeros_like(m, dtype=bool)
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] >= min_area:
            out |= lab == k
    return out


def segment_body(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (body_mask, bg_color). Flat studio background assumed (verified via border std)."""
    H, W, _ = rgb.shape
    f = rgb.astype(np.float32)
    b = 8
    border = np.concatenate(
        [f[:b].reshape(-1, 3), f[-b:].reshape(-1, 3), f[:, :b].reshape(-1, 3), f[:, -b:].reshape(-1, 3)]
    )
    bg = np.median(border, 0)
    dist = np.linalg.norm(f - bg, axis=2)

    # Floor shadows are bg colour scaled darker: same chromaticity, lower brightness.
    chroma = f / (f.sum(2, keepdims=True) + 1e-6)
    bg_chroma = bg / bg.sum()
    chroma_dist = np.linalg.norm(chroma - bg_chroma, axis=2) * 1000  # ~0 for shadows

    sure_fg = (dist > 28) & ~((chroma_dist < 2.0) & (dist < 60))
    sure_fg = cv2.erode(sure_fg.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    sure_bg = dist < 5

    gc = np.full((H, W), cv2.GC_PR_BGD, np.uint8)
    gc[dist > 9] = cv2.GC_PR_FGD
    gc[sure_bg] = cv2.GC_BGD
    gc[sure_fg] = cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), gc, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
    body = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    body &= dist > 6  # pure background (e.g. the gap between the legs) is never body
    body = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    body = _fill_holes(_largest_component(body), max_area=3000)
    return body, bg


def clip_floor_shadow(body: np.ndarray, rgb: np.ndarray, bg: np.ndarray, ankle_y: int) -> np.ndarray:
    """Below the ankles, the floor shadow has the same chroma as the plaster feet. Keep only pixels
    in each leg's column band (feet), which is all the apparel pipeline needs from that zone."""
    H, W = body.shape
    out = body.copy()
    row = np.nonzero(body[ankle_y])[0]
    if len(row) == 0:
        return out
    runs = [(s, e) for s, e in _runs(body[ankle_y]) if e - s > 8]
    keep = np.zeros(W, bool)
    for s, e in runs:
        w = e - s
        keep[max(0, s - int(0.9 * w)): min(W, e + int(0.9 * w))] = True
    dist = np.linalg.norm(rgb.astype(np.float32) - bg, axis=2)
    zone = np.zeros_like(body)
    zone[ankle_y:] = True
    out[zone & ~keep[None, :]] = False
    out[zone & (dist < 26)] = False  # soft floor shadow between/around the feet
    out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)).astype(bool)
    out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)
    out[:ankle_y] = body[:ankle_y]
    return _fill_holes(_largest_component(out), max_area=3000)


def segment_base_garments(rgb: np.ndarray, body: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Split the dark base clothing into top (tee) and bottom (shorts).

    The tee hem casts a thin shadow line onto the shorts; per column we take the darkest row in
    the overlap band, then smooth that into a hem curve.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lum = rgb.astype(np.float32).mean(2)
    # base garments are much darker than the plaster mannequin
    plaster = np.percentile(lum[body], 90)  # brightest decile = plaster, robust to garment share
    f = rgb.astype(np.float32)
    # Base clothing is dark AND cool (B>R); plaster in shadow is dark but warm (R>B).
    cool = (f[..., 2] - f[..., 0]) > 2.0
    garments = body & (lum < min(150.0, plaster * 0.7)) & cool
    garments = cv2.morphologyEx(garments.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    garments = _remove_small(garments.astype(bool), 2000)
    garments = _fill_holes(garments)

    ys, xs = np.nonzero(garments)
    y0, y1 = ys.min(), ys.max()
    h = y1 - y0
    band0, band1 = int(y0 + 0.30 * h), int(y0 + 0.70 * h)

    # per-column darkest row inside the band, only where garment exists above and below
    sm = cv2.GaussianBlur(lum, (0, 0), sigmaX=4, sigmaY=0.8)
    hem = np.full(rgb.shape[1], -1, np.int32)
    for x in range(rgb.shape[1]):
        col = garments[band0:band1, x]
        if col.sum() < (band1 - band0) * 0.9:
            continue
        hem[x] = band0 + int(np.argmin(sm[band0:band1, x]))
    valid = np.nonzero(hem >= 0)[0]
    if len(valid) < 20:
        raise RuntimeError("Could not locate base top/bottom boundary on mannequin")
    # robust smoothing: median filter then linear-ish fit (hems are near-straight)
    hv = hem[valid].astype(np.float32)
    med = np.median(hv)
    keep = np.abs(hv - med) < 12
    coef = np.polyfit(valid[keep], hv[keep], 2)
    xs_all = np.arange(rgb.shape[1])
    hem_curve = np.polyval(coef, xs_all)
    hem_curve = np.clip(hem_curve, band0, band1)
    yy = np.arange(rgb.shape[0])[:, None]
    # the shadow line itself belongs to the bottom garment (it is cast on the shorts)
    above = yy < np.round(hem_curve)[None, :] - 1
    top = garments & above
    bottom = garments & ~above
    top = _largest_component(top)
    bottom = _remove_small(bottom, 2000)
    info = {"hem_y_center": float(np.polyval(coef, (valid.min() + valid.max()) / 2)),
            "hem_x_range": [int(valid.min()), int(valid.max())]}
    return top, bottom, info


def _runs(row: np.ndarray) -> list[tuple[int, int]]:
    """Return [start, end) runs of True in a 1D bool array."""
    d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
    s = np.nonzero(d == 1)[0]
    e = np.nonzero(d == -1)[0]
    return list(zip(s.tolist(), e.tolist()))


def compute_landmarks(body: np.ndarray, top: np.ndarray, bottom: np.ndarray) -> dict:
    """Geometric landmarks for a front-facing standing mannequin (A-pose).

    Image coordinates (x right, y down). 'left'/'right' are IMAGE left/right.
    """
    H, W = body.shape
    ys, xs = np.nonzero(body)
    head_top = int(ys.min())
    feet_bottom = int(ys.max())
    cx = float(np.median(xs[(ys > head_top) & (ys < head_top + 0.12 * (feet_bottom - head_top))]))

    # --- upper body from base tee
    ty, tx = np.nonzero(top)
    neck_y = int(ty.min())
    tee_hem_y = int(np.percentile(ty[np.abs(tx - cx) < 40], 99))
    # neck opening: tee columns near centre whose topmost tee pixel is lowest
    collar_x = [x for x in range(int(cx) - 80, int(cx) + 81) if top[:, x].any()]
    neck_front_y = int(max(np.argmax(top[:, x]) for x in collar_x))

    def outer(mask, y):
        row = np.nonzero(mask[y])[0]
        return (int(row.min()), int(row.max())) if len(row) else (None, None)

    # torso edges: tee extent just above its hem (sleeves never reach this low on a tee)
    torso_l, torso_r = outer(top, tee_hem_y - 12)

    # --- arms: non-garment body pixels lateral to the torso, between neck and hands
    arms = body & ~top & ~bottom
    arms[: neck_y + 20] = False
    arm_l = _largest_component(arms & (np.arange(W)[None, :] < torso_l - 1))
    arm_r = _largest_component(arms & (np.arange(W)[None, :] > torso_r + 1))

    # Sleeve hem: the arm skin above the hem is only a thin anti-aliased rim along the sleeve
    # outline, so the hem is where the arm becomes substantially wide. The slanted hem runs from
    # its outer end (first row at 50% of typical arm width) to its inner end (95%) = armpit.
    def sleeve_hem(arm):
        yy, _ = np.nonzero(arm)
        if len(yy) == 0:
            return None
        a0, a1 = yy.min(), yy.max()
        widths = np.array([arm[y].sum() for y in range(a0, a1 + 1)])
        med = np.median(widths[int(0.25 * len(widths)): int(0.55 * len(widths))])
        try:
            r_out = a0 + int(np.nonzero(widths >= 0.5 * med)[0][0])
            r_in = a0 + int(np.nonzero(widths >= 0.95 * med)[0][0])
        except IndexError:
            return None
        r_in = max(r_in, r_out)
        mid = (r_out + r_in) // 2
        xs_mid = np.nonzero(arm[mid])[0]
        return {
            "center": [int(xs_mid.mean()), int(mid)],
            "outer_y": int(r_out),
            "inner": [int(np.nonzero(arm[r_in])[0].mean()), int(r_in)],
            "width": int(widths[r_in - a0]),
        }

    hem_l, hem_r = sleeve_hem(arm_l), sleeve_hem(arm_r)
    if hem_l and hem_r:
        armpit_y = int((hem_l["inner"][1] + hem_r["inner"][1]) / 2)
        sleeve_end_l, sleeve_end_r = hem_l["center"], hem_r["center"]
        sleeve_open_w = int((hem_l["width"] + hem_r["width"]) / 2)
    else:  # fallback proportions
        armpit_y = int(neck_y + 0.33 * (tee_hem_y - neck_y))
        sleeve_end_l, sleeve_end_r = [int(torso_l - 40), armpit_y], [int(torso_r + 40), armpit_y]
        sleeve_open_w = 70

    # shoulder points: tee outline about a third of the way from neck to armpit
    sh_y = int(neck_y + 0.35 * (armpit_y - neck_y))
    sh_l, sh_r = outer(top, sh_y)

    def wrist(arm):
        yy, xx = np.nonzero(arm)
        a0, a1 = yy.min(), yy.max()
        best, by = 1e9, a1
        # search lower half of the arm (above the hand) for minimum width
        for y in range(int(a0 + 0.45 * (a1 - a0)), int(a0 + 0.85 * (a1 - a0))):
            row = np.nonzero(arm[y])[0]
            if len(row) == 0:
                continue
            wdt = row.max() - row.min()
            if wdt < best:
                best, by = wdt, y
        row = np.nonzero(arm[by])[0]
        return [int((row.min() + row.max()) / 2), int(by)], int(a1), int(best)

    wrist_l, hand_end_l, wrist_w_l = wrist(arm_l)
    wrist_r, hand_end_r, wrist_w_r = wrist(arm_r)

    # --- lower body from base shorts
    by_, bx_ = np.nonzero(bottom)
    waist_y = int(by_.min())
    shorts_hem_y = int(by_.max())
    crotch_y = None
    for y in range(waist_y + 10, shorts_hem_y):
        runs = [(s, e) for s, e in _runs(bottom[y]) if e - s > 5]
        if len(runs) >= 2:
            crotch_y = y
            break
    if crotch_y is None:
        crotch_y = int(waist_y + 0.45 * (shorts_hem_y - waist_y))
    wl, wr = outer(bottom, waist_y + 6)

    # legs: body below shorts hem, split by centre gap
    legs = body & ~bottom & (np.arange(H)[:, None] > crotch_y)
    leg_l = _largest_component(legs & (np.arange(W)[None, :] < cx))
    leg_r = _largest_component(legs & (np.arange(W)[None, :] >= cx))

    def ankle(leg):
        yy, _ = np.nonzero(leg)
        a0, a1 = yy.min(), yy.max()
        best, by = 1e9, a1
        for y in range(int(a0 + 0.70 * (a1 - a0)), int(a0 + 0.95 * (a1 - a0))):
            row = np.nonzero(leg[y])[0]
            if len(row) == 0:
                continue
            if row.max() - row.min() < best:
                best, by = row.max() - row.min(), y
        row = np.nonzero(leg[by])[0]
        return [int((row.min() + row.max()) / 2), int(by)]

    ankle_l = ankle(leg_l)
    ankle_r = ankle(leg_r)
    ankle_y = int((ankle_l[1] + ankle_r[1]) / 2)
    knee_y = int(crotch_y + 0.48 * (ankle_y - crotch_y))

    return {
        "center_x": cx,
        "head_top_y": head_top,
        "feet_bottom_y": feet_bottom,
        "neck_y": neck_y,
        "neck_front_y": neck_front_y,
        "shoulder_y": sh_y,
        "shoulder_l": [sh_l, sh_y],
        "shoulder_r": [sh_r, sh_y],
        "armpit_y": armpit_y,
        "torso_lr_at_armpit": [int(torso_l), int(torso_r)],
        "base_sleeve_end_l": sleeve_end_l,
        "base_sleeve_end_r": sleeve_end_r,
        "base_sleeve_opening": sleeve_open_w,
        "wrist_l": wrist_l,
        "wrist_r": wrist_r,
        "wrist_width": int((wrist_w_l + wrist_w_r) / 2),
        "hand_end_y": int(max(hand_end_l, hand_end_r)),
        "base_top_hem_y": tee_hem_y,
        "waist_y": waist_y,
        "waist_lr": [wl, wr],
        "crotch_y": crotch_y,
        "base_bottom_hem_y": shorts_hem_y,
        "knee_y": knee_y,
        "ankle_l": ankle_l,
        "ankle_r": ankle_r,
        "ankle_y": ankle_y,
    }


def build_cache(d: Path) -> dict:
    ref = d / "reference.png"
    rgb = np.asarray(Image.open(ref).convert("RGB"))
    body, bg = segment_body(rgb)
    top, bottom, hem_info = segment_base_garments(rgb, body)
    lm = compute_landmarks(body, top, bottom)
    body = clip_floor_shadow(body, rgb, bg, lm["ankle_y"])
    lm = compute_landmarks(body, top, bottom)
    skin = body & ~top & ~bottom
    masks = {"body": body, "background": ~body, "base_top": top, "base_bottom": bottom, "skin": skin}
    (d / "masks").mkdir(exist_ok=True)
    for n, m in masks.items():
        Image.fromarray((m * 255).astype(np.uint8)).save(d / "masks" / f"{n}.png")
    meta = {
        "id": d.name,
        "cache_version": CACHE_VERSION,
        "sha256": _sha256(ref),
        "size": [rgb.shape[1], rgb.shape[0]],
        "background_rgb": [round(float(v), 1) for v in bg],
        "hem": hem_info,
        "landmarks": lm,
        "mask_area": {n: int(m.sum()) for n, m in masks.items()},
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    render_debug(rgb, masks, lm).save(d / "debug.png")
    return meta


def render_debug(rgb: np.ndarray, masks: dict[str, np.ndarray], lm: dict) -> Image.Image:
    out = rgb.astype(np.float32).copy()
    tint = {"base_top": (255, 60, 60), "base_bottom": (60, 120, 255), "skin": (60, 200, 90)}
    for n, c in tint.items():
        m = masks[n]
        out[m] = out[m] * 0.45 + np.array(c) * 0.55
    edge = cv2.morphologyEx(masks["body"].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    out[edge] = (255, 0, 255)
    im = Image.fromarray(out.clip(0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    W = rgb.shape[1]
    for k, v in lm.items():
        if k.endswith("_y") and isinstance(v, int):
            dr.line([(0, v), (W, v)], fill=(255, 160, 0), width=1)
            dr.text((4, v - 11), k, fill=(200, 90, 0))
        elif isinstance(v, list) and len(v) == 2 and all(isinstance(t, (int, float)) for t in v) and not k.endswith("lr") and "lr_" not in k:
            x, y = v
            dr.ellipse([x - 5, y - 5, x + 5, y + 5], outline=(255, 0, 0), width=2)
            dr.text((x + 7, y - 6), k, fill=(180, 0, 0))
    return im
