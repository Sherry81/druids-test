"""Replay backend: reuse candidate renders saved by an earlier run (e.g. generated on Colab).

Lets the deterministic post-processing (matting, colour, compositing, QA) be re-run and tuned on a
CPU-only machine without regenerating. Point it at a run directory containing `candidates/`.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from ..errors import BackendUnavailableError
from .base import GenRequest, TryOnBackend


class ReplayBackend(TryOnBackend):
    name = "replay"

    def __init__(self, replay_dir: str | Path | None = None, **_):
        if not replay_dir:
            raise BackendUnavailableError("--replay-dir is required with --backend replay")
        self.dir = Path(replay_dir)
        cand = self.dir / "candidates"
        if not cand.exists():
            raise BackendUnavailableError(f"No candidates/ folder in {self.dir}")
        self.cand = cand
        meta_p = cand / "candidates.json"
        self.meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}

    def generate(self, req: GenRequest) -> list[Image.Image]:
        files = sorted(self.cand.glob("seed_*.png"))
        if not files:
            raise BackendUnavailableError(f"No seed_*.png candidates in {self.cand}")
        outs = []
        for f in files:
            im = Image.open(f).convert("RGB")
            if im.size != req.person.size:
                im = im.resize(req.person.size, Image.LANCZOS)
            im.info["seed"] = int(f.stem.split("_")[1])
            outs.append(im)
        return outs

    def describe(self) -> dict:
        return {"name": self.name, "dir": str(self.dir), "source": self.meta.get("backend")}
