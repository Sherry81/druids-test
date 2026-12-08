"""Pluggable generation backends. All take a 768x1024 person crop + mask + garment image and return
candidate renders at the same size."""

from __future__ import annotations

from .base import GenRequest, TryOnBackend


def get_backend(name: str, **kw) -> TryOnBackend:
    name = name.lower()
    if name == "catvton":
        from .catvton import CatVTONBackend

        return CatVTONBackend(**kw)
    if name == "replay":
        from .replay import ReplayBackend

        return ReplayBackend(**kw)
    if name == "warp":
        from .warp import WarpBackend

        return WarpBackend(**kw)
    from ..errors import BackendUnavailableError

    raise BackendUnavailableError(f"Unknown backend '{name}'. Choose catvton | replay | warp")


__all__ = ["GenRequest", "TryOnBackend", "get_backend"]
