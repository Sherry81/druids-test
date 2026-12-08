"""CPU tests: input errors, mannequin cache, fit plans, and the alignment guarantees of the outputs.

Generation uses the non-generative `warp` backend so these run anywhere; the guarantees under test
(sizes, opaque-pixel identity, overlay == mannequin) are backend-independent.
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vton.categories import resolve
from vton.errors import InvalidInputError, UnreadableFileError, UnsupportedFileError
from vton.io_validate import load_image
from vton.mannequin import load_mannequin
from vton.masks import GEN_H, GEN_W, plan_fit
from vton.pipeline import RunConfig, derive_name, run
from vton.product_prep import prepare_product

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "Mens_Virtual_Try_On_Assets" / "products"


# ---------------------------------------------------------------- input handling

def test_unsupported_extension(tmp_path):
    f = tmp_path / "a.webp"
    Image.new("RGB", (600, 600), "red").save(f, "WEBP")
    with pytest.raises(UnsupportedFileError):
        load_image(f)


def test_misleading_extension(tmp_path):
    f = tmp_path / "a.png"
    Image.new("RGB", (600, 600), "red").save(f, "BMP")
    with pytest.raises(UnsupportedFileError):
        load_image(f)


def test_corrupt_file(tmp_path):
    f = tmp_path / "a.jpg"
    f.write_bytes(b"\xff\xd8\xff\xe0 not really a jpeg")
    with pytest.raises(UnreadableFileError):
        load_image(f)


def test_truncated_png(tmp_path):
    src = P / "01_men_polo" / "midnight_pique.png"
    f = tmp_path / "t.png"
    f.write_bytes(src.read_bytes()[:5000])
    with pytest.raises(UnreadableFileError):
        load_image(f)


def test_too_small(tmp_path):
    f = tmp_path / "s.png"
    Image.new("RGB", (100, 100), "red").save(f)
    with pytest.raises(InvalidInputError):
        load_image(f)


def test_low_res_and_blur_are_flagged_not_rejected(tmp_path):
    src = Image.open(P / "01_men_polo" / "midnight_pique.png").resize((300, 300)).resize((400, 400), Image.BILINEAR)
    f = tmp_path / "lr.jpg"
    src.convert("RGB").save(f, quality=60)
    li = load_image(f)
    assert "product:low_resolution" in li.flags


def test_rgba_input_flattened(tmp_path):
    f = tmp_path / "a.png"
    a = np.zeros((600, 600, 4), np.uint8)
    a[100:500, 100:500] = (20, 30, 90, 255)
    Image.fromarray(a, "RGBA").save(f)
    li = load_image(f)
    assert li.image.mode == "RGB" and li.had_alpha


# ---------------------------------------------------------------- mannequin + fit

def test_mannequin_cache():
    m = load_mannequin("men_mannequin")
    assert m.size == (1122, 1402)
    lm = m.landmarks
    assert lm["neck_y"] < lm["armpit_y"] < lm["base_top_hem_y"] <= lm["waist_y"] + 5 < lm["crotch_y"] < lm["knee_y"] < lm["ankle_y"]
    # base garments are disjoint and non-trivial
    assert not (m.masks["base_top"] & m.masks["base_bottom"]).any()
    assert m.masks["base_top"].sum() > 80000 and m.masks["base_bottom"].sum() > 30000
    # leg gap is background
    assert m.masks["background"][1000, int(lm["center_x"])]


@pytest.mark.parametrize("rel,cat", [
    ("01_men_polo/midnight_pique.png", "polo"),
    ("02_men_half_zip_midlayer/burgundy_fleece.png", "midlayer"),
    ("07_men_shorts/stone_chino.png", "shorts"),
    ("04_men_pants/olive_cargo.png", "trousers"),
])
def test_fit_plans(rel, cat):
    m = load_mannequin("men_mannequin")
    c = resolve(cat)
    prod = prepare_product(Image.open(P / rel), c)
    plan = plan_fit(m, c, prod.shape)
    x0, y0, x1, y1 = plan.crop
    assert abs((x1 - x0) / (y1 - y0) - GEN_W / GEN_H) < 0.01
    assert not (plan.agnostic & plan.protect).any()
    # the repaint region covers the base garment it must hide
    assert (plan.must_cover & ~plan.agnostic).sum() / plan.must_cover.sum() < 0.01
    if cat == "midlayer":
        assert plan.params["sleeve"] == "long"
    if cat == "shorts":
        assert m.landmarks["base_bottom_hem_y"] < plan.params["hem_y"] <= m.landmarks["knee_y"] + 10


def test_name_derivation():
    assert derive_name("x/01_men_polo/midnight_pique.png") == "men-polo-midnight-pique"


# ---------------------------------------------------------------- alignment guarantees

def test_outputs_align(tmp_path):
    rep = run(RunConfig(product=str(P / "07_men_shorts" / "stone_chino.png"), category="shorts",
                        out_dir=str(tmp_path), backend="warp", use_parser=False), log=lambda *_: None)
    man = Image.open(rep["outputs"]["mannequin"])
    tr = Image.open(rep["outputs"]["transparent"])
    base = load_mannequin("men_mannequin").image
    assert man.size == tr.size == base.size == (1122, 1402)
    assert tr.mode == "RGBA" and man.mode == "RGB"
    a = np.asarray(tr)
    opaque = a[..., 3] == 255
    assert opaque.sum() > 10000
    assert (np.asarray(man)[opaque] == a[..., :3][opaque]).all()
    # true transparency outside the garment
    assert (a[..., 3] == 0).mean() > 0.8
    al = rep["alignment"]
    assert al["opaque_pixels_identical"] and al["sizes_match"]
    assert al["overlay_on_base_max_diff_excl_shadow"] <= 1
    assert Path(rep["outputs"]["mannequin"]).name == "men-shorts-stone-chino_mannequin.png"
    assert "backend:warp_is_not_generative(test_only)" in rep["flags"]
