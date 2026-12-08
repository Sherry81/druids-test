"""Pluggable generation backends. All take a 768x1024 person crop + mask + garment image and return
candidate renders at the same size."""

from __future__ import annotations

from .base import GenRequest, TryOnBackend


_CACHE: dict = {}


def get_backend(name: str, **kw) -> TryOnBackend:
    name = name.lower()
    if name == "catvton":
        # model weights load once per process (batch runs, the UI) instead of once per garment
        key = (name, tuple(sorted(kw.items())))
        if key not in _CACHE:
            from .catvton import CatVTONBackend

            _CACHE[key] = CatVTONBackend(**kw)
        return _CACHE[key]
    if name == "replay":
        from .replay import ReplayBackend

        return ReplayBackend(**kw)
    if name == "warp":
        from .warp import WarpBackend

        return WarpBackend(**kw)
    from ..errors import BackendUnavailableError

    raise BackendUnavailableError(f"Unknown backend '{name}'. Choose catvton | replay | warp")


__all__ = ["GenRequest", "TryOnBackend", "get_backend"]
