"""End-to-end orchestration: inputs -> fit plan -> N candidate renders -> extraction -> outputs + QA."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from . import __version__, matting, qa
from .backends import GenRequest, get_backend
from .categories import Category, resolve
from .composite import build_outputs, color_correct, contact_shadow
from .io_validate import load_image
from .mannequin import load_mannequin
from .masks import GEN_H, GEN_W, FitPlan, plan_fit
from .previews import write_previews
from .product_prep import prepare_product


@dataclass
class RunConfig:
    product: str
    mannequin: str = "men_mannequin"
    category: str | None = None
    details: list[str] = field(default_factory=list)
    name: str | None = None
    out_dir: str = "outputs"
    backend: str = "catvton"
    backend_opts: dict = field(default_factory=dict)
    seeds: list[int] = field(default_factory=lambda: [42, 7, 123, 2024])
    steps: int = 50
    guidance: float = 2.5
    use_parser: bool = True
    shadow: bool = True
    color_match: bool = True
    overrides: dict = field(default_factory=dict)  # fit overrides: hem_y, sleeve, ease, ...
    closure: str | None = None  # explicit user instruction, e.g. "zipped" / "open" (passed to report)


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def derive_name(product_path: str) -> str:
    p = Path(product_path)
    parent = re.sub(r"^\d+[_-]*", "", p.parent.name)
    stem = p.stem
    return slugify(f"{parent}-{stem}") if parent else slugify(stem)


def guess_category(product_path: str) -> str | None:
    s = str(product_path).lower()
    for key, cat in [("half_zip", "midlayer"), ("half-zip", "midlayer"), ("midlayer", "midlayer"), ("polo", "polo"),
                     ("hoodie", "hoodie"), ("jogger", "trousers"), ("trouser", "trousers"), ("pants", "trousers"),
                     ("shorts", "shorts"), ("belt", "belt"), ("sock", "socks"), ("cap", "cap"), ("beanie", "beanie"),
                     ("tee", "tshirt"), ("t-shirt", "tshirt"), ("shirt", "top")]:
        if key in s:
            return cat
    return None


def _crop_to_gen(img: np.ndarray, crop) -> Image.Image:
    x0, y0, x1, y1 = crop
    return Image.fromarray(img[y0:y1, x0:x1]).resize((GEN_W, GEN_H), Image.LANCZOS)


def _mask_to_gen(m: np.ndarray, crop) -> np.ndarray:
    import cv2

    x0, y0, x1, y1 = crop
    return cv2.resize(m[y0:y1, x0:x1].astype(np.uint8), (GEN_W, GEN_H), interpolation=cv2.INTER_NEAREST) > 0


def _plan_to_gen(plan: FitPlan, crop) -> FitPlan:
    """The same fit plan expressed in the render's own (higher-resolution) crop coordinates."""
    from dataclasses import replace

    oz = None if plan.opening_zone is None else _mask_to_gen(plan.opening_zone, crop)
    return replace(plan, agnostic=_mask_to_gen(plan.agnostic, crop), protect=_mask_to_gen(plan.protect, crop),
                   must_cover=_mask_to_gen(plan.must_cover, crop), crop=(0, 0, GEN_W, GEN_H), opening_zone=oz)


def _parse_full_to_gen(full: np.ndarray, region: str, crop) -> np.ndarray | None:
    """Run the clothes parser on the full-body canvas (it needs body context), map into render space."""
    import cv2

    from . import parsing

    if not parsing.available():
        return None
    try:
        p = parsing.garment_probability(full, region)
    except Exception:
        return None
    x0, y0, x1, y1 = crop
    return cv2.resize(p[y0:y1, x0:x1], (GEN_W, GEN_H), interpolation=cv2.INTER_LINEAR)


def _gen_to_canvas(alpha_g: np.ndarray, fg_g: np.ndarray, crop, canvas_hw) -> tuple[np.ndarray, np.ndarray]:
    """Area-downsample alpha and *premultiplied* colour from render space into the canvas crop. This
    is what gives clean sub-pixel anti-aliased edges instead of stair-steps."""
    import cv2

    x0, y0, x1, y1 = crop
    w, h = x1 - x0, y1 - y0
    a = cv2.resize(alpha_g.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    pm = cv2.resize(fg_g.astype(np.float32) * alpha_g[..., None], (w, h), interpolation=cv2.INTER_AREA)
    f = pm / np.maximum(a[..., None], 1e-6)
    a[a < 1.5 / 255] = 0.0
    a[a > 1 - 0.5 / 255] = 1.0
    H, W = canvas_hw
    alpha = np.zeros((H, W), np.float32)
    fg = np.zeros((H, W, 3), np.float32)
    alpha[y0:y1, x0:x1] = a
    fg[y0:y1, x0:x1] = f
    return alpha, fg


def _paste_back(base: np.ndarray, gen_crop: Image.Image, crop, region_mask: np.ndarray) -> np.ndarray:
    """Full-canvas view of a render (for debugging and contact-shadow estimation): downsample into
    the crop and paste only inside the repaint region (feathered); elsewhere the untouched reference."""
    import cv2

    x0, y0, x1, y1 = crop
    g = np.asarray(gen_crop.resize((x1 - x0, y1 - y0), Image.LANCZOS)).astype(np.float32)
    out = base.astype(np.float32).copy()
    m = cv2.dilate(region_mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 3)[y0:y1, x0:x1, None]
    out[y0:y1, x0:x1] = g * m + out[y0:y1, x0:x1] * (1 - m)
    return out.round().clip(0, 255).astype(np.uint8)


def run(cfg: RunConfig, log=print) -> dict:
    t0 = time.time()
    timings = {}
    flags: list[str] = []

    # 1. inputs
    prod_li = load_image(cfg.product, role="product")
    flags += prod_li.flags
    detail_imgs = []
    for d in cfg.details:
        li = load_image(d, role="detail")
        flags += li.flags
        detail_imgs.append(li)
    cat_name = cfg.category or guess_category(cfg.product)
    if not cat_name:
        from .errors import InvalidInputError

        raise InvalidInputError("Could not infer the garment category; pass --category")
    cat: Category = resolve(cat_name)
    if not cat.supported:
        flags.append(f"category:{cat.name}_best_effort_only")
    man = load_mannequin(cfg.mannequin)
    base = man.array
    name = cfg.name or derive_name(cfg.product)
    out = Path(cfg.out_dir) / name
    (out / "candidates").mkdir(parents=True, exist_ok=True)
    (out / "debug").mkdir(exist_ok=True)
    timings["load"] = time.time() - t0

    # 2. product + fit
    t = time.time()
    prod = prepare_product(prod_li.image, cat)
    flags += prod.flags
    plan: FitPlan = plan_fit(man, cat, prod.shape, cfg.overrides)
    timings["prep"] = time.time() - t
    log(f"[fit] {cat.name}: {plan.params} crop={plan.crop}")

    # 3. generate candidates on a high-res crop
    t = time.time()
    backend = get_backend(cfg.backend, **cfg.backend_opts)
    person = _crop_to_gen(base, plan.crop)
    x0, y0, x1, y1 = plan.crop
    mask_crop = Image.fromarray((plan.agnostic[y0:y1, x0:x1] * 255).astype(np.uint8)).resize((GEN_W, GEN_H), Image.NEAREST)
    garment_in = prod.model_input((GEN_W, GEN_H))
    req = GenRequest(person, mask_crop, garment_in, cat.name, cat.region, cfg.seeds, cfg.steps, cfg.guidance)
    cands = backend.generate(req)
    if backend.is_debug:
        flags.append(f"backend:{backend.name}_is_not_generative(test_only)")
    person.save(out / "debug" / "person_crop.png")
    mask_crop.save(out / "debug" / "mask_crop.png")
    garment_in.save(out / "debug" / "garment_input.png")
    for i, c in enumerate(cands):
        seed = c.info.get("seed", cfg.seeds[i] if i < len(cfg.seeds) else i)
        c.save(out / "candidates" / f"seed_{seed}.png")
    (out / "candidates" / "candidates.json").write_text(json.dumps(
        {"backend": backend.describe(), "seeds": cfg.seeds, "crop": plan.crop, "steps": cfg.steps,
         "guidance": cfg.guidance}, indent=2))
    timings["generate"] = time.time() - t
    log(f"[gen] {len(cands)} candidates in {timings['generate']:.1f}s via {backend.name}")

    # 4. rank candidates on a cheap hard segmentation, matte only the winner.
    #    All extraction happens in render space (the 768x1024 crop) for maximum edge precision.
    t = time.time()
    plan_g = _plan_to_gen(plan, plan.crop)
    base_g = np.asarray(person)
    masks_g = {k: _mask_to_gen(v, plan.crop) for k, v in man.masks.items()}
    scored = []
    parser_used = False
    palette = matting.product_palette(prod.rgb, prod.mask)
    for i, c in enumerate(cands):
        g = np.asarray(c.convert("RGB"))
        full_i = _paste_back(base, c, plan.crop, plan.agnostic)
        p_full = _parse_full_to_gen(full_i, plan.region, plan.crop) if cfg.use_parser else None
        p, pinfo = matting.garment_probability(g, base_g, plan_g, prod.rgb, prod.mask, masks_g, cfg.use_parser,
                                               p_parse_full=p_full)
        parser_used = parser_used or pinfo.get("parser", False)
        hard = matting.segment(g, p, plan_g)
        hard, tinfo = matting.trim_opening(g, hard, plan_g, palette)
        g_fill, hard, finfo = matting.cover_base(g, hard, plan_g)
        finfo = {**finfo, **tinfo}
        m = qa.candidate_metrics(g_fill, hard.astype(np.float32), plan_g, base_g, masks_g, prod.lab_stats["median"],
                                 palette)
        s = qa.candidate_score(m)
        scored.append((s, i, g_fill, p, hard, {**m, "fill": finfo, "colour_sep": pinfo.get("colour_separability")}))
        log(f"[rank] cand {i}: score={s:.2f} {m} fill={finfo}")
    scored.sort(key=lambda r: r[0])
    s, best_i, g, p, hard, m_hard = scored[0]
    full = _paste_back(base, cands[best_i], plan.crop, plan.agnostic)
    if not parser_used and cfg.use_parser:
        flags.append("extraction:parser_unavailable(colour_cues_only)")
    timings["rank"] = time.time() - t

    # 5. alpha matte (render space) -> canvas + colour + composite
    t = time.time()
    alpha_g, fg_g, minfo = matting.matte(g, hard, plan_g, prob=p)
    alpha, fg = _gen_to_canvas(alpha_g, fg_g, plan.crop, base.shape[:2])
    import cv2

    deep_protect = cv2.erode(plan.protect.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    alpha[deep_protect] = 0.0  # keep the 1px anti-aliasing at cuffs/collars, nothing deeper
    cinfo = {"applied": False}
    if cfg.color_match:
        fg, cinfo = color_correct(fg, alpha, prod.lab_stats["median"])
    shade = None
    if cfg.shadow:
        shade = contact_shadow(full, base, alpha, man.masks["skin"] | man.masks["background"])
    man_img, trans_img, binfo = build_outputs(base, alpha, fg, shade)
    man_p = out / f"{name}_mannequin.png"
    trans_p = out / f"{name}_transparent.png"
    man_img.save(man_p, optimize=False)
    trans_img.save(trans_p, optimize=False)
    timings["matte_composite"] = time.time() - t

    # 6. QA on the written files (re-read from disk to check what reviewers will see)
    t = time.time()
    man_r, trans_r = Image.open(man_p), Image.open(trans_p)
    man_r.load()
    trans_r.load()
    final = qa.final_checks(man.image, man_r, trans_r, shade)
    rgba = np.asarray(trans_r)
    m_final = qa.candidate_metrics(rgba[..., :3], rgba[..., 3].astype(np.float32) / 255, plan, base, man.masks,
                                   prod.lab_stats["median"], palette)
    flags += qa.review_flags(m_final, final)
    previews = write_previews(out / "preview", name, man.image, man_r, trans_r, prod_li.image, man.landmarks,
                              plan.region, plan.params)
    # debug artefacts
    Image.fromarray((p * 255).clip(0, 255).astype(np.uint8)).save(out / "debug" / "garment_prob_gen.png")
    Image.fromarray((hard * 255).astype(np.uint8)).save(out / "debug" / "hard_mask_gen.png")
    Image.fromarray((alpha_g * 255).astype(np.uint8)).save(out / "debug" / "alpha_gen.png")
    Image.fromarray((plan.agnostic * 255).astype(np.uint8)).save(out / "debug" / "fit_mask.png")
    Image.fromarray(full).save(out / "debug" / "render_full.png")
    timings["qa"] = time.time() - t
    timings["total"] = time.time() - t0

    status = "review" if flags else "pass"
    report = {
        "status": status,
        "flags": flags,
        "name": name,
        "version": __version__,
        "inputs": {
            "product": str(cfg.product), "details": cfg.details, "mannequin": cfg.mannequin,
            "category": cat.name, "closure_instruction": cfg.closure,
            "product_metrics": prod_li.metrics, "product_segmentation": prod.metrics.get("segmentation"),
            "product_shape": {k: (float(v) if isinstance(v, np.floating) else v) for k, v in prod.shape.items()},
        },
        "outputs": {"mannequin": str(man_p), "transparent": str(trans_p), "previews": previews},
        "fit": {**plan.params, "crop": list(plan.crop)},
        "generation": {"backend": backend.describe(), "seeds": cfg.seeds, "steps": cfg.steps,
                       "guidance": cfg.guidance, "selected_candidate": best_i,
                       "ranking": [{"candidate": i, "score": round(s, 3), **mm} for s, i, *_, mm in scored]},
        "extraction": {"parser": parser_used, **minfo, "color_correction": cinfo, "composite": binfo},
        "metrics": m_final,
        "alignment": final,
        "timings_s": {k: round(v, 2) for k, v in timings.items()},
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    log(f"[done] {status} {flags} -> {out} ({timings['total']:.1f}s)")
    return report
