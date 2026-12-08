"""Input validation: clear errors for bad files, soft flags for weak-but-usable sources."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .errors import InvalidInputError, UnreadableFileError, UnsupportedFileError

SUPPORTED_EXT = {".jpg", ".jpeg", ".png"}
SUPPORTED_FORMATS = {"JPEG", "PNG", "MPO"}  # MPO = multi-picture JPEG from some cameras

MIN_SHORT_SIDE_HARD = 256  # below this we refuse
MIN_SHORT_SIDE_SOFT = 512  # below this we flag for review
BLUR_LAPLACIAN_SOFT = 40.0  # variance of Laplacian on 512px-normalised grey image
MAX_PIXELS = 50_000_000


@dataclass
class LoadedImage:
    path: Path
    image: Image.Image  # RGB (alpha flattened onto white) or RGBA if `keep_alpha`
    had_alpha: bool
    flags: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


def _laplacian_var(rgb: Image.Image) -> float:
    g = rgb.convert("L")
    s = 512 / max(g.size)
    if s < 1:
        g = g.resize((round(g.width * s), round(g.height * s)), Image.LANCZOS)
    a = np.asarray(g, dtype=np.float32)
    lap = (
        -4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]
    )
    return float(lap.var())


def load_image(path: str | Path, *, role: str = "product", keep_alpha: bool = False) -> LoadedImage:
    """Load and validate a JPEG/PNG. Raises typed errors; returns soft quality flags."""
    p = Path(path)
    if not p.exists():
        raise InvalidInputError(f"{role} file does not exist", path=str(p))
    if not p.is_file():
        raise InvalidInputError(f"{role} path is not a file", path=str(p))
    if p.suffix.lower() not in SUPPORTED_EXT:
        raise UnsupportedFileError(
            f"Unsupported {role} file type '{p.suffix or '(none)'}'. Use JPEG or PNG", path=str(p)
        )
    if p.stat().st_size == 0:
        raise UnreadableFileError(f"{role} file is empty", path=str(p))

    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        with Image.open(p) as im:
            fmt = im.format
            if fmt not in SUPPORTED_FORMATS:
                raise UnsupportedFileError(
                    f"{role} file is {fmt}, not JPEG/PNG (extension is misleading)", path=str(p)
                )
            im.load()  # force full decode so truncated files fail here
            im = ImageOps.exif_transpose(im)
    except (UnsupportedFileError,):
        raise
    except Image.DecompressionBombError as e:
        raise InvalidInputError(f"{role} image is too large ({e})", path=str(p)) from e
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as e:
        raise UnreadableFileError(f"Could not decode {role} image: {e}", path=str(p)) from e

    flags: list[str] = []
    metrics: dict = {"format": fmt, "mode": im.mode, "size": list(im.size)}

    if im.mode in ("I;16", "I;16B", "I;16L", "I"):
        flags.append(f"{role}:16bit_converted")
        arr = np.asarray(im, dtype=np.float32)
        im = Image.fromarray((arr / max(arr.max(), 1) * 255).astype(np.uint8))
    if im.mode == "CMYK":
        flags.append(f"{role}:cmyk_converted")

    had_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
    if had_alpha:
        rgba = im.convert("RGBA")
        if keep_alpha:
            out = rgba
        else:
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            out = Image.alpha_composite(bg, rgba).convert("RGB")
    else:
        out = im.convert("RGB")

    short = min(out.size)
    if short < MIN_SHORT_SIDE_HARD:
        raise InvalidInputError(
            f"{role} image is too small ({out.width}x{out.height}); need at least "
            f"{MIN_SHORT_SIDE_HARD}px on the short side",
            path=str(p),
        )
    if short < MIN_SHORT_SIDE_SOFT:
        flags.append(f"{role}:low_resolution")

    blur = _laplacian_var(out.convert("RGB"))
    metrics["laplacian_var"] = round(blur, 2)
    if blur < BLUR_LAPLACIAN_SOFT:
        flags.append(f"{role}:blurry")

    rgb = np.asarray(out.convert("RGB"))
    if rgb.std() < 4:
        raise InvalidInputError(f"{role} image is blank/uniform", path=str(p))

    return LoadedImage(path=p, image=out, had_alpha=had_alpha, flags=flags, metrics=metrics)
