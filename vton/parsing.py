"""Optional semantic clothes parser (SegFormer-B2 fine-tuned on ATR clothes, MIT licence).

Gives a per-pixel probability that a pixel is upper/lower clothing. Used as one of three signals in
garment extraction. If `transformers`/`torch` are missing, extraction falls back to colour/diff cues
and the result is flagged.
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image

MODEL_ID = os.environ.get("VTON_PARSER", "mattmdjaga/segformer_b2_clothes")
LABELS = {
    0: "background", 1: "hat", 2: "hair", 3: "sunglasses", 4: "upper", 5: "skirt", 6: "pants",
    7: "dress", 8: "belt", 9: "lshoe", 10: "rshoe", 11: "face", 12: "lleg", 13: "rleg",
    14: "larm", 15: "rarm", 16: "bag", 17: "scarf",
}
GARMENT_LABELS = {"upper": [4, 7, 17], "lower": [5, 6, 7, 8], "accessory": [1, 8, 9, 10]}

_cache: dict = {}


def available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return True
    except ImportError:
        return False


def _load():
    if "model" in _cache:
        return _cache["proc"], _cache["model"], _cache["device"]
    import torch
    from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = SegformerImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForSemanticSegmentation.from_pretrained(MODEL_ID).to(device).eval()
    _cache.update(proc=proc, model=model, device=device)
    return proc, model, device


def garment_probability(rgb: np.ndarray, region: str) -> np.ndarray:
    """P(garment of this region) per pixel, same HxW as `rgb`."""
    import torch

    proc, model, device = _load()
    im = Image.fromarray(rgb)
    inputs = proc(images=im, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**inputs).logits  # 1 x C x h x w
        logits = torch.nn.functional.interpolate(logits, size=rgb.shape[:2], mode="bilinear", align_corners=False)
        prob = logits.softmax(1)[0]
    idx = GARMENT_LABELS.get(region, GARMENT_LABELS["upper"])
    return prob[idx].sum(0).float().cpu().numpy()
