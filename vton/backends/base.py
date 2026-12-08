from __future__ import annotations

from dataclasses import dataclass, field

from PIL import Image


@dataclass
class GenRequest:
    person: Image.Image  # RGB, GEN_W x GEN_H crop of the mannequin
    mask: Image.Image  # L, 255 = repaint
    garment: Image.Image  # RGB, garment on white, GEN_W x GEN_H
    category: str
    region: str  # upper | lower | accessory
    seeds: list[int]
    steps: int = 50
    guidance: float = 2.5
    extra: dict = field(default_factory=dict)


class TryOnBackend:
    name = "base"
    is_debug = False  # True for non-generative test backends; results are always flagged

    def generate(self, req: GenRequest) -> list[Image.Image]:
        raise NotImplementedError

    def describe(self) -> dict:
        return {"name": self.name}
