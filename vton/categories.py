"""Garment categories and how each maps onto the mannequin body."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Category:
    name: str
    region: str  # "upper" | "lower" | "accessory"
    supported: bool  # fully supported by the VTON path; unsupported => always flagged for review
    sleeve: str | None = None  # "short" | "long" | None (auto from product shape)
    length: str | None = None  # bottoms: "short" | "long" | None (auto)
    has_closure: bool = False
    clip_prompts: tuple[str, ...] = ()


CATEGORIES: dict[str, Category] = {
    c.name: c
    for c in [
        Category("tshirt", "upper", True, sleeve="short",
                 clip_prompts=("a photo of a t-shirt",)),
        Category("polo", "upper", True, sleeve="short", has_closure=True,
                 clip_prompts=("a photo of a polo shirt with a collar and buttons",)),
        Category("midlayer", "upper", True, sleeve="long", has_closure=True,
                 clip_prompts=("a photo of a half-zip fleece pullover", "a photo of a zip sweater")),
        Category("hoodie", "upper", True, sleeve="long",
                 clip_prompts=("a photo of a hoodie sweatshirt",)),
        Category("top", "upper", True,
                 clip_prompts=("a photo of a shirt",)),
        Category("shorts", "lower", True, length="short",
                 clip_prompts=("a photo of shorts",)),
        Category("trousers", "lower", True, length="long",
                 clip_prompts=("a photo of trousers", "a photo of cargo pants", "a photo of jogger pants")),
        Category("belt", "accessory", False, clip_prompts=("a photo of a belt",)),
        Category("socks", "accessory", False, clip_prompts=("a photo of socks",)),
        Category("cap", "accessory", False, clip_prompts=("a photo of a baseball cap",)),
        Category("beanie", "accessory", False, clip_prompts=("a photo of a knitted beanie hat",)),
    ]
}

# Friendly aliases accepted on the CLI.
ALIASES = {
    "t-shirt": "tshirt", "tee": "tshirt", "shirt": "top", "upper": "top",
    "half-zip": "midlayer", "halfzip": "midlayer", "fleece": "midlayer", "sweater": "midlayer",
    "pants": "trousers", "jogger": "trousers", "joggers": "trousers", "lower": "trousers",
    "short": "shorts", "hat": "cap", "beanies": "beanie", "caps": "cap", "belts": "belt", "sock": "socks",
}


def resolve(name: str) -> Category:
    key = name.strip().lower()
    key = ALIASES.get(key, key)
    if key not in CATEGORIES:
        from .errors import InvalidInputError

        raise InvalidInputError(
            f"Unknown category '{name}'. Choose one of: {', '.join(CATEGORIES)}"
        )
    return CATEGORIES[key]
