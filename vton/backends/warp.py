"""Non-generative test backend (CPU): scales the product cut-out into the fit mask's bounding box.

It exists ONLY to exercise the pipeline wiring (extraction, matting, compositing, QA) on machines
without a GPU. Its output is not a try-on and every result it produces is flagged for review.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from .base import GenRequest, TryOnBackend


class WarpBackend(TryOnBackend):
    name = "warp"
    is_debug = True

    def __init__(self, **_):
        pass

    def generate(self, req: GenRequest) -> list[Image.Image]:
        person = np.asarray(req.person.convert("RGB")).astype(np.float32)
        mask = np.asarray(req.mask.convert("L")) > 127
        ys, xs = np.nonzero(mask)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        g = np.asarray(req.garment.convert("RGB")).astype(np.float32)
        gm = np.linalg.norm(g - 255, axis=2) > 12
        gy, gx = np.nonzero(gm)
        crop = Image.fromarray(g[gy.min(): gy.max() + 1, gx.min(): gx.max() + 1].astype(np.uint8))
        cm = Image.fromarray((gm[gy.min(): gy.max() + 1, gx.min(): gx.max() + 1] * 255).astype(np.uint8))
        crop = np.asarray(crop.resize((x1 - x0, y1 - y0), Image.LANCZOS)).astype(np.float32)
        cm = np.asarray(cm.resize((x1 - x0, y1 - y0), Image.LANCZOS).filter(ImageFilter.GaussianBlur(1))) / 255.0
        cm = cm * mask[y0:y1, x0:x1]
        out = person.copy()
        region = out[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = crop * cm[..., None] + region * (1 - cm[..., None])
        return [Image.fromarray(out.clip(0, 255).astype(np.uint8)) for _ in req.seeds[:1]]
