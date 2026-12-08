"""Review previews: overlays, light/dark/checker backgrounds, 200% edge crops, contact sheet."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .composite import overlay


def checker(size, s=16, c1=(205, 205, 205), c2=(250, 250, 250)) -> Image.Image:
    W, H = size
    yy, xx = np.mgrid[0:H, 0:W]
    m = ((yy // s + xx // s) % 2).astype(bool)
    a = np.where(m[..., None], np.array(c1, np.uint8), np.array(c2, np.uint8))
    return Image.fromarray(a.astype(np.uint8))


def on_color(layer: Image.Image, color) -> Image.Image:
    return overlay(Image.new("RGB", layer.size, color), layer)


def zoom_boxes(alpha: np.ndarray, landmarks: dict, region: str, plan_params: dict, size=150) -> dict:
    """Pick difficult edges to inspect at 200%: neck, a cuff/sleeve end, hem, and the busiest edge."""
    H, W = alpha.shape
    lm = landmarks
    cx = int(lm["center_x"])
    boxes = {}

    def box(x, y):
        x0 = int(np.clip(x - size // 2, 0, W - size))
        y0 = int(np.clip(y - size // 2, 0, H - size))
        return (x0, y0, x0 + size, y0 + size)

    if region == "upper":
        boxes["neck"] = box(cx, lm["neck_y"] + 15)
        y_end = plan_params.get("sleeve_end_y", lm["base_sleeve_end_l"][1])
        col = np.nonzero(alpha[min(H - 1, y_end - 6)] > 0.5)[0]
        x_end = int(col.min()) + 25 if len(col) else lm["base_sleeve_end_l"][0]
        boxes["cuff_left"] = box(x_end, y_end)
        boxes["hem"] = box(lm["torso_lr_at_armpit"][1], plan_params.get("hem_y", lm["base_top_hem_y"]))
    elif region == "lower":
        boxes["waist"] = box(lm["waist_lr"][0] + 20, lm["waist_y"] + 15)
        hy = plan_params.get("hem_y", lm["base_bottom_hem_y"])
        boxes["hem_left"] = box(lm["ankle_l"][0] if plan_params.get("length") == "long" else lm["waist_lr"][0] + 40, hy)
        boxes["crotch"] = box(cx, lm["crotch_y"] + 20)
    else:
        ys, xs = np.nonzero(alpha > 0.5)
        if len(ys):
            boxes["item"] = box(int(xs.mean()), int(ys.mean()))
    return boxes


def zoom(img: Image.Image, b, factor=2) -> Image.Image:
    c = img.crop(b)
    return c.resize((c.width * factor, c.height * factor), Image.NEAREST)


def write_previews(out: Path, name: str, base: Image.Image, man: Image.Image, trans: Image.Image,
                   product: Image.Image, landmarks: dict, region: str, plan_params: dict) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    ov = overlay(base, trans)
    variants = {
        "overlay_on_base": ov,
        "on_white": on_color(trans, (255, 255, 255)),
        "on_black": on_color(trans, (0, 0, 0)),
        "on_checker": overlay(checker(trans.size), trans),
    }
    for k, im in variants.items():
        p = out / f"{name}_{k}.png"
        im.save(p)
        paths[k] = str(p)

    # 200% crops on light/dark and over the mannequin
    alpha = np.asarray(trans)[..., 3].astype(np.float32) / 255
    boxes = zoom_boxes(alpha, landmarks, region, plan_params)
    rows = []
    for label, b in boxes.items():
        tiles = [zoom(man, b), zoom(variants["on_white"], b), zoom(variants["on_black"], b), zoom(variants["on_checker"], b)]
        w, h = tiles[0].size
        row = Image.new("RGB", (w * 4 + 30, h + 22), (255, 255, 255))
        d = ImageDraw.Draw(row)
        d.text((4, 4), f"{label} @200%  (mannequin | white | black | checker)", fill=(0, 0, 0))
        for i, t in enumerate(tiles):
            row.paste(t, (i * (w + 10), 22))
        rows.append(row)
    if rows:
        Z = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), "white")
        y = 0
        for r in rows:
            Z.paste(r, (0, y))
            y += r.height
        p = out / f"{name}_zoom200.png"
        Z.save(p)
        paths["zoom200"] = str(p)

    # contact sheet
    th = 600
    def fit(im):
        s = th / im.height
        return im.convert("RGB").resize((round(im.width * s), th), Image.LANCZOS)
    tiles = [("product", fit(product)), ("base", fit(base)), ("mannequin", fit(man)),
             ("transparent", fit(variants["on_checker"])), ("overlay on base", fit(ov)),
             ("on black", fit(variants["on_black"]))]
    W = sum(t.width for _, t in tiles) + 10 * (len(tiles) + 1)
    S = Image.new("RGB", (W, th + 40), (255, 255, 255))
    d = ImageDraw.Draw(S)
    x = 10
    for label, t in tiles:
        S.paste(t, (x, 30))
        d.text((x, 8), label, fill=(0, 0, 0))
        x += t.width + 10
    p = out / f"{name}_contact_sheet.png"
    S.save(p)
    paths["contact_sheet"] = str(p)
    return paths
