"""Fit planning: where on the mannequin the garment may be rendered, and which crop to render.

The "agnostic" mask is the region the try-on model repaints. It is derived from cached mannequin
landmarks/masks plus scale-free measurements of the product silhouette, so sleeve length, hem
height and looseness follow the actual product rather than a fixed template.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .categories import Category
from .mannequin import Mannequin

GEN_W, GEN_H = 768, 1024  # model resolution (3:4)


@dataclass
class FitPlan:
    category: str
    region: str
    agnostic: np.ndarray  # bool HxW: pixels the model may repaint
    protect: np.ndarray  # bool HxW: pixels that must never become garment (head, hands, feet...)
    must_cover: np.ndarray  # bool HxW: base garment pixels the new garment is expected to hide
    crop: tuple[int, int, int, int]  # x0, y0, x1, y1 in canvas coords, aspect GEN_W:GEN_H
    params: dict = field(default_factory=dict)
    # where the base garment may legitimately show through the new one (necklines, plackets):
    # never auto-filled by the coverage step
    opening_zone: np.ndarray | None = None


def _disk(r: int) -> np.ndarray:
    r = max(1, int(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    return cv2.dilate(m.astype(np.uint8), _disk(r)) > 0


def _rows(H: int, y0: int, y1: int) -> np.ndarray:
    r = np.zeros((H, 1), bool)
    r[max(0, y0): max(0, y1)] = True
    return r


def _crop_box(mask: np.ndarray, pad: float = 0.07) -> tuple[int, int, int, int]:
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    w, h = x1 - x0, y1 - y0
    x0 -= pad * w
    x1 += pad * w
    y0 -= pad * h
    y1 += pad * h
    w, h = x1 - x0, y1 - y0
    target = GEN_W / GEN_H
    if w / h < target:  # too tall -> widen
        nw = h * target
        x0 -= (nw - w) / 2
        x1 = x0 + nw
    else:  # too wide -> heighten
        nh = w / target
        y0 -= (nh - h) / 2
        y1 = y0 + nh
    w, h = x1 - x0, y1 - y0
    if w > W or h > H:  # cannot fit -> largest 3:4 box inside the canvas centred on the mask
        s = min(W / w, H / h)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        w, h = w * s, h * s
        x0, y0 = cx - w / 2, cy - h / 2
    # shift inside the canvas
    x0 = min(max(0.0, x0), W - w)
    y0 = min(max(0.0, y0), H - h)
    return int(round(x0)), int(round(y0)), int(round(x0 + w)), int(round(y0 + h))


def plan_fit(m: Mannequin, cat: Category, shape: dict, overrides: dict | None = None) -> FitPlan:
    overrides = overrides or {}
    if cat.region == "upper":
        plan = _plan_upper(m, cat, shape, overrides)
    elif cat.region == "lower":
        plan = _plan_lower(m, cat, shape, overrides)
    else:
        plan = _plan_accessory(m, cat)
    plan.crop = _crop_box(plan.agnostic | plan.must_cover)
    return plan


# --------------------------------------------------------------------------- upper body


def _plan_upper(m: Mannequin, cat: Category, shape: dict, ov: dict) -> FitPlan:
    lm = m.landmarks
    H, W = m.masks["body"].shape
    body, tee, skin = m.masks["body"], m.masks["base_top"], m.masks["skin"]
    sleeve = ov.get("sleeve") or cat.sleeve or shape.get("sleeve_guess", "short")
    loose = cat.name in ("midlayer", "hoodie")
    ease = ov.get("ease", 1.14 if loose else 1.06)

    torso_l, torso_r = lm["torso_lr_at_armpit"]
    torso_w = torso_r - torso_l
    side_margin = int((ease - 1) * torso_w / 2) + 6

    # Hem height from the product's length:body-width ratio. A flat-lay's width is half the chest
    # circumference, which is ~1.1x the visible front width of the torso it wraps.
    ratio = shape.get("length_to_body_width", 1.62)
    hem_est = lm["neck_y"] + ratio * torso_w * ease * 1.10
    base_hem = lm["base_top_hem_y"]
    hem_y = int(np.clip(ov.get("hem_y", hem_est), base_hem + 12, base_hem + 80))

    # --- torso: base tee torso widened by ease, extended to the hem
    torso = tee.copy()
    torso &= np.arange(W)[None, :] >= torso_l - 2
    torso &= np.arange(W)[None, :] <= torso_r + 2
    torso = cv2.dilate(torso.astype(np.uint8), np.ones((1, 2 * side_margin + 1), np.uint8)) > 0
    ext = np.zeros_like(torso)
    y_a = lm["base_top_hem_y"] - 30
    xs_hem = np.nonzero(tee[y_a])[0]
    xl, xr = (xs_hem.min(), xs_hem.max()) if len(xs_hem) else (torso_l, torso_r)
    ext[y_a:hem_y, max(0, xl - side_margin): min(W, xr + side_margin + 1)] = True
    torso |= ext

    # --- shoulders/sleeves: everything the tee covers outside the torso, widened
    sleeves = _dilate(tee & ~torso, 4 + (6 if loose else 2))

    # arms (skin lateral to torso)
    arms = skin & ((np.arange(W)[None, :] < torso_l - 2) | (np.arange(W)[None, :] > torso_r + 2))
    arms &= _rows(H, lm["neck_y"] + 30, lm["hand_end_y"] + 1)
    if sleeve == "long":
        wrist_y = int((lm["wrist_l"][1] + lm["wrist_r"][1]) / 2)
        cuff_y = wrist_y + int(ov.get("cuff_extra", 6))
        # A mask that hugs the arm outline makes the model read the region as "arm" and paint bare
        # forearms (observed: all 4 seeds rendered a long-sleeve fleece with short sleeves). Use the
        # convex hull of each arm, generously widened, so a sleeve silhouette is the natural fill.
        arm_cover = np.zeros_like(arms)
        for side in (np.arange(W)[None, :] < lm["center_x"], np.arange(W)[None, :] >= lm["center_x"]):
            part = arms & side & _rows(H, 0, cuff_y)
            pts = np.column_stack(np.nonzero(part)[::-1]).astype(np.int32)
            if len(pts) > 10:
                hull = cv2.convexHull(pts)
                tmp = np.zeros(arms.shape, np.uint8)
                cv2.fillConvexPoly(tmp, hull, 1)
                arm_cover |= tmp > 0
        arm_cover = _dilate(arm_cover, int(ov.get("sleeve_pad", 16 if loose else 10)))
        arm_cover &= _rows(H, 0, cuff_y + 4)
        sleeve_end_y = cuff_y
    else:
        base_end = int((lm["base_sleeve_end_l"][1] + lm["base_sleeve_end_r"][1]) / 2)
        sleeve_end_y = base_end + int(ov.get("sleeve_extra", 22))
        arm_cover = arms & _rows(H, 0, sleeve_end_y)
        arm_cover = _dilate(arm_cover, 8)
        arm_cover &= _rows(H, 0, sleeve_end_y + 6)
    sleeves |= arm_cover

    # --- collar zone: room for collars / stand collars / hood above the tee neckline
    collar_h = int(ov.get("collar_h", {"midlayer": 46, "hoodie": 70, "polo": 30}.get(cat.name, 16)))
    neck_rows = slice(max(0, lm["neck_y"] - collar_h), lm["neck_front_y"] + 6)
    head_and_neck = body & ~tee & _rows(H, 0, lm["neck_front_y"] + 6)
    collar = np.zeros_like(body)
    collar[neck_rows] = True
    neck_x = np.nonzero(body[max(0, lm["neck_y"] - 8)])[0]
    nl, nr = (neck_x.min(), neck_x.max()) if len(neck_x) else (lm["center_x"] - 50, lm["center_x"] + 50)
    pad = 22 if cat.name in ("midlayer", "hoodie") else 12
    collar &= (np.arange(W)[None, :] >= nl - pad) & (np.arange(W)[None, :] <= nr + pad)
    # never cover the face: limit to a band hugging the neck
    face_limit = lm["neck_y"] - collar_h
    collar &= _rows(H, face_limit, H)

    agn = torso | sleeves | collar | _dilate(tee, 3)

    # --- protected: head above collar zone, hands, everything below the hem band
    hands = skin & _rows(H, (sleeve_end_y + 14) if sleeve == "long" else lm["hand_end_y"] - 140, H)
    hands &= (np.arange(W)[None, :] < torso_l - 2) | (np.arange(W)[None, :] > torso_r + 2)
    if sleeve != "long":
        hands = skin & ~_dilate(arms & _rows(H, 0, sleeve_end_y), 2) & (
            (np.arange(W)[None, :] < torso_l - 2) | (np.arange(W)[None, :] > torso_r + 2)
        ) & _rows(H, sleeve_end_y + 10, H)
    head = head_and_neck & _rows(H, 0, face_limit)
    legs = body & _rows(H, hem_y + 30, H)
    protect = head | hands | legs
    agn &= ~protect
    agn = cv2.morphologyEx(agn.astype(np.uint8), cv2.MORPH_CLOSE, _disk(7)) > 0
    agn &= ~protect

    # front neckline / placket opening (where the base tee may legitimately show): the area just
    # around the base tee's front neck, not the shoulders beside the collar
    opening = np.zeros_like(body)
    opening[max(0, lm["neck_y"] - collar_h): lm["neck_front_y"] + 90, int(nl) + 4: int(nr) - 3] = True

    return FitPlan(
        cat.name, "upper", agn, protect, tee.copy(), (0, 0, W, H),
        {"sleeve": sleeve, "ease": ease, "hem_y": hem_y, "hem_est": round(float(hem_est), 1),
         "sleeve_end_y": sleeve_end_y, "collar_h": collar_h, "side_margin": side_margin},
        opening_zone=opening,
    )


# --------------------------------------------------------------------------- lower body


def _plan_lower(m: Mannequin, cat: Category, shape: dict, ov: dict) -> FitPlan:
    lm = m.landmarks
    H, W = m.masks["body"].shape
    body, tee, shorts, skin = (m.masks[k] for k in ("body", "base_top", "base_bottom", "skin"))
    length = ov.get("length") or cat.length or shape.get("length_guess", "long")
    wl, wr = lm["waist_lr"]
    waist_w = wr - wl

    ratio = shape.get("length_to_waist", 2.55 if length == "long" else 1.2)
    hem_est = lm["waist_y"] + ratio * waist_w * 1.0
    if length == "long":
        lo, hi = lm["ankle_y"] - 30, lm["ankle_y"] + 50
        taper = shape.get("hem_to_waist", 1.0) < 0.75  # joggers / tapered cuffs
        hem_margin = 8 if taper else 20
    else:
        lo, hi = lm["base_bottom_hem_y"] + 15, lm["knee_y"] + 10
        hem_margin = 30
    hem_y = int(np.clip(ov.get("hem_y", hem_est), lo, hi))
    hem_margin = int(ov.get("hem_margin", hem_margin))

    legs_and_hips = (shorts | (body & ~tee)) & _rows(H, lm["waist_y"] - 6, hem_y + 1)
    # exclude arms/hands: keep only columns of the hip span
    hip_l, hip_r = wl - 40, wr + 40
    cols = (np.arange(W)[None, :] >= hip_l) & (np.arange(W)[None, :] <= hip_r)
    legs_and_hips &= cols

    # row-wise widening: thin at the waist, `hem_margin` at the hem
    agn = np.zeros_like(body)
    for y in range(lm["waist_y"] - 6, hem_y + 1):
        xs = np.nonzero(legs_and_hips[y])[0]
        if len(xs) == 0:
            continue
        t = (y - lm["waist_y"]) / max(1, hem_y - lm["waist_y"])
        mg = int(6 + (hem_margin - 6) * min(1.0, max(0.0, t)) ** 0.8)
        # each run (leg) widened independently, crotch gap may close in the mask
        d = np.diff(np.concatenate([[0], legs_and_hips[y].astype(np.int8), [0]]))
        for s, e in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
            agn[y, max(0, s - mg): min(W, e + mg)] = True
    # cover the full base shorts
    agn |= _dilate(shorts, 3)
    agn = cv2.morphologyEx(agn.astype(np.uint8), cv2.MORPH_CLOSE, _disk(9)) > 0

    # protect: the tee (garment sits under it), hands/arms, upper body, feet
    arms = skin & ~cols
    protect = tee | _dilate(arms, 3) | (body & _rows(H, 0, lm["waist_y"] - 6))
    protect |= body & _rows(H, max(hem_y + 25, lm["ankle_y"] + 60), H)
    agn &= ~protect

    return FitPlan(
        cat.name, "lower", agn, protect, shorts.copy(), (0, 0, W, H),
        {"length": length, "hem_y": hem_y, "hem_est": round(float(hem_est), 1), "hem_margin": hem_margin},
    )


# --------------------------------------------------------------------------- accessories (best effort)


def _plan_accessory(m: Mannequin, cat: Category) -> FitPlan:
    lm = m.landmarks
    H, W = m.masks["body"].shape
    body = m.masks["body"]
    agn = np.zeros_like(body)
    cx = int(lm["center_x"])
    if cat.name in ("cap", "beanie"):
        y1 = lm["head_top_y"] + int(0.45 * (lm["neck_y"] - lm["head_top_y"]))
        agn[max(0, lm["head_top_y"] - 40): y1, cx - 110: cx + 110] = True
    elif cat.name == "belt":
        agn[lm["waist_y"] - 4: lm["waist_y"] + 36] = True
        agn &= _dilate(m.masks["base_bottom"], 6)
    elif cat.name == "socks":
        agn = body & _rows(H, lm["ankle_y"] - 90, H)
        agn = _dilate(agn, 6)
    protect = body & ~_dilate(agn, 2)
    return FitPlan(cat.name, "accessory", agn, protect, np.zeros_like(body), (0, 0, W, H), {})
