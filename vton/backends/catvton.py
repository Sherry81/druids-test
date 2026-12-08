"""CatVTON backend (https://huggingface.co/spaces/zhengchong/CatVTON (source; original GitHub repo was removed), CC BY-NC-SA 4.0 weights).

Requires a CUDA GPU (T4 is enough in fp16), the CatVTON repo on disk (env CATVTON_DIR, default
./third_party/CatVTON) and its weights from the Hugging Face hub (downloaded on first use).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from PIL import Image

from ..errors import BackendUnavailableError
from .base import GenRequest, TryOnBackend

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_CKPT = os.environ.get("CATVTON_BASE", "booksforcharlie/stable-diffusion-inpainting")
ATTN_CKPT = os.environ.get("CATVTON_ATTN", "zhengchong/CatVTON")


class CatVTONBackend(TryOnBackend):
    name = "catvton"

    def __init__(self, version: str = "mix", dtype: str = "fp16", **_):
        self.version = version
        self.dtype = dtype
        self._pipe = None
        self._mask_proc = None

    def _load(self):
        if self._pipe is not None:
            return
        try:
            import torch
        except ImportError as e:
            raise BackendUnavailableError("PyTorch is not installed (needed for catvton)") from e
        if not torch.cuda.is_available():
            raise BackendUnavailableError(
                "catvton needs a CUDA GPU. Run in the Colab notebook (notebooks/colab_run.ipynb) "
                "or use --backend replay with candidates generated elsewhere"
            )
        repo = Path(os.environ.get("CATVTON_DIR", REPO_ROOT / "third_party" / "CatVTON"))
        if not (repo / "model" / "pipeline.py").exists():
            raise BackendUnavailableError(
                f"CatVTON repo not found at {repo}. Run scripts/setup_gpu.sh or set CATVTON_DIR"
            )
        sys.path.insert(0, str(repo))
        from diffusers.image_processor import VaeImageProcessor
        from huggingface_hub import snapshot_download
        from model.pipeline import CatVTONPipeline  # type: ignore

        attn_path = snapshot_download(repo_id=ATTN_CKPT, allow_patterns=[f"{self.version}-*/**", f"{self.version}/**", "*.json"])
        wd = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[self.dtype]
        kw = dict(base_ckpt=BASE_CKPT, attn_ckpt=attn_path, attn_ckpt_version=self.version,
                  weight_dtype=wd, use_tf32=True, device="cuda")
        try:
            # Plaster mannequins trip the NSFW checker; we never render people.
            self._pipe = CatVTONPipeline(**kw, skip_safety_check=True)
        except TypeError:
            self._pipe = CatVTONPipeline(**kw)
            if hasattr(self._pipe, "safety_checker"):
                self._pipe.safety_checker = None
        self._mask_proc = VaeImageProcessor(
            vae_scale_factor=8, do_normalize=False, do_binarize=True, do_convert_grayscale=True
        )

    def generate(self, req: GenRequest) -> list[Image.Image]:
        import torch

        self._load()
        W, H = req.person.size
        mask = self._mask_proc.blur(req.mask.convert("L"), blur_factor=int(req.extra.get("mask_blur", 9)))
        outs = []
        for seed in req.seeds:
            g = torch.Generator(device="cuda").manual_seed(int(seed))
            t = time.time()
            res = self._pipe(
                image=req.person.convert("RGB"),
                condition_image=req.garment.convert("RGB"),
                mask=mask,
                num_inference_steps=req.steps,
                guidance_scale=req.guidance,
                height=H,
                width=W,
                generator=g,
            )[0]
            res.info["gen_seconds"] = round(time.time() - t, 2)
            outs.append(res.convert("RGB").resize((W, H), Image.LANCZOS) if res.size != (W, H) else res.convert("RGB"))
        return outs

    def describe(self) -> dict:
        return {"name": self.name, "version": self.version, "base": BASE_CKPT, "attn": ATTN_CKPT, "dtype": self.dtype}
