# Virtual Try-On — Approach, Checks and Results

## Results (three required examples plus one bonus)

| Example | Status | ΔE00 vs product | Base garment visible | Halo (L*) | Opaque pixels identical | Overlay diff |
|---|---|---|---|---|---|---|
| Short-sleeve top — polo, midnight piqué | pass | 1.80 | 0.86% | 2.2 | yes | ≤1 (rounding) |
| Zippered midlayer — half-zip, burgundy fleece | pass | 0.80 | 0.00% | 2.8 | yes | 0 |
| Shorts — stone chino | pass | 0.64 | 0.05% | 2.9 | yes | ≤1 (rounding) |
| Bonus trousers — olive cargo | pass | 1.90 | 0.16% | 2.1 | yes | 0 |

Every output is **1122 × 1402**, the mannequin reference's native size. Each folder in [examples/](examples/) contains:
- the product photo and the mannequin reference
- both PNGs
- the overlay on the original base
- the layer on white, black and checkerboard
- 200% edge crops (neck, cuff and hem)
- a contact sheet
- `report.json`

## Core idea: align by construction

The mannequin PNG is **never** the raw diffusion image. The pipeline:
1. renders the garment on the mannequin,
2. extracts that garment as one alpha-matted layer (`F`, `A`),
3. writes `transparent = RGBA(F, A)` and `mannequin = F·A + base·(1−A)`.

So canvas size, pose, proportions and framing are the reference's own pixels. Every fully opaque garment pixel is the same bits in both files. Overlaying the transparent PNG on the base at (0, 0) reproduces the mannequin PNG.

`report.json` re-checks all of this on the written files: sizes match, opaque pixels are identical, and the overlay-on-base diff is computed.

## Fit

- **Mannequin registry.** For each reference, the pipeline builds and caches (once, on CPU) masks for the body, background, base tee, base shorts and skin, plus geometric landmarks: neck, shoulders, sleeve hems, armpits, wrists, waist, crotch, knee and ankles.
  - The silhouette comes from colour distance plus GrabCut.
  - The base garments come from their cool, dark chroma; plaster shadows are warm.
  - Tee and shorts are split at the tee hem's cast-shadow line.
  - `mannequins/<id>/debug.png` shows the result. A new mannequin is one command: `vton mannequin add`.
- **Product measurement.** The flat-lay is segmented, then measured for sleeve type and length/width ratios. These are scale-free, so they transfer to the mannequin's own torso and waist widths.
- **Fit mask.** This is the region the model may repaint, built per category:
  - tops: torso widened by an ease factor, a collar zone, and sleeves to the measured length;
  - bottoms: from the tee hem down to the measured hem, flaring per leg.

  Head, hands and feet are always protected. Bottoms start under the tee hem, so the tee overlaps the waistband naturally.
- **High-resolution crop.** The model works on a 3:4 crop of the relevant body region. That's about 1.5–1.6× upscale, so garment detail is generated above canvas resolution.

## Product fidelity

- **Model.** CatVTON, a mask-based try-on built on SD-1.5 inpainting, conditioned directly on the product image. It runs **4 seeds** per garment.
- **Automatic candidate ranking**, on:
  - CIEDE2000 colour distance between the product's median colour and the rendered garment's
  - an **off-palette** penalty: garment pixels whose colour isn't among the product's dominant colours
  - base-garment coverage, mannequin residue, garment area, mask-clipped edges and fragments

  This matters. On the polo, 3 of 4 seeds rendered grey or two-tone shirts, and only seed 123 was navy. The ranking picks it every time (ΔE 1.8 vs 19–44).
- **Clamped Lab colour correction.** After the cut-out, a mild shift moves the garment's median colour toward the product's, capped at ±8 L and ±6 a/b, so shading and texture survive.

## Alpha masking and edges

Extraction runs at the render's own 768×1024 resolution, not the canvas:
1. **Garment probability** fuses three cues:
   - a SegFormer clothes parser run on the **full-body** view, because on a legs-only crop it confuses beige chinos with plaster;
   - product-colour likelihood, weighted by how separable the product colour is from the mannequin;
   - change versus the untouched base.
2. **Residue suppression.** Pixels much closer to a mannequin colour than to the product are excluded, but only against mannequin colours that are actually distinct from the product. Navy vs grey tee isn't tested; navy vs plaster is.
3. **GrabCut, seeded by that map.** A small morphological opening trims cast-shadow tails under cuffs.
4. **Coverage fill.** Where the render's silhouette is slightly narrower than the base tee (it happened on the polo shoulders), thin slivers, plus the base garment's 1–2 px anti-aliased rim and sharpening halo, are filled with the garment's own colour, using garment-only normalized convolution, plus mirrored fabric texture. Necklines and plackets are never filled.
5. **Closed-form matting** (pymatting) on a 3 px trimap band:
   - confidently non-garment pixels are fixed as background, so narrow gaps such as the underarm wedge aren't "closed" by matting;
   - foreground colour estimation removes the background's colour from edge pixels, so there are no light or dark halos.
6. **Area-downsampling into the canvas**, using premultiplied colour, which gives clean anti-aliased edges instead of stair-steps.

## Alignment checks

The following are verified automatically on the saved PNGs, in `report.json → alignment`:
- `sizes_match`: base, mannequin and transparent PNGs have identical dimensions
- `opaque_pixels_identical`: every A = 255 pixel is bit-identical in both outputs
- `overlay_on_base_max_diff_excl_shadow`: transparent PNG composited over the original reference vs the mannequin PNG
- `halo_L`: edge colour vs the adjacent interior colour, which catches light and dark fringes

The previews show the layer on white, black and checkerboard, plus 200% crops of the neck, cuff and hem.

Contact shadows, under sleeve and shorts hems, are carried from the render onto the mannequin PNG only. They never touch opaque garment pixels, so the pixel identity holds. That's why the overlay check excludes shadow pixels. `--no-shadow` turns them off.

## Difficult case: the zippered midlayer

This was resolved over three iterations.
1. **All 4 seeds came out short-sleeved.** My explanation is that the arm mask hugged the arm outline, so the model read the region as "arm" and painted bare forearms.
   - **Fix:** a widened convex hull per arm, down to the wrist, similar to CatVTON's own masking. Every seed now has long sleeves.
2. **Grey plaster neck kept inside the stand collar.** The parser's soft boundary marked it as garment. The colour-residue check was switched off because the product's colours included the **zip's grey metal**, which made the fleece look "inseparable" from the grey tee.
   - **Fix:** separability is measured on dominant fabric colours only (≥5% of pixels), and per mannequin colour cluster.
3. **The ranking then preferred a seed that invented a light-grey turtleneck** under the collar. Its colour scores were fine, because a small patch barely moves a median.
   - **Fix:** an off-palette penalty in ranking. The selected render is now the zipped burgundy stand collar that matches the product.
4. **A first attempt at cleaning the neckline over-corrected.** Dropping every off-palette pixel inside the opening also removed the dark zip tape and the shadowed inner collar. The grey base tee then showed through in blotches, which was only visible at 200%.
   - **Fix:** remove only off-palette regions that **touch the garment's outer edge**, such as shadowed plaster neck above the collar or an invented undershirt. Regions enclosed by fabric, like zip tape, are kept.

## When the workflow flags results for review

Results are never silently "fixed". `status: review` comes with machine-readable reasons:

| Area | Flags |
|---|---|
| Input | unreadable or unsupported files are rejected with an exit code; weak sources (<512 px, blurry by Laplacian variance, low contrast vs background, garment cut off by the frame) are processed but flagged |
| Fidelity | colour shift > 8 ΔE00; > 4% of garment pixels in colours absent from the product |
| Fit | > 2% of the base garment still visible; garment much smaller than the fit region; edges clipped by the mask boundary (e.g. a cropped hem) |
| Alpha | mannequin residue > 1%; halo; fragmented layer |
| Alignment | size mismatch; opaque pixels differ; overlay mismatch |
| Scope | accessories (belts, socks, caps, beanies) run best-effort and are always flagged |
| Debug | the non-generative test backend is always flagged |

## Models, services, time and cost

| Component | Licence | Use |
|---|---|---|
| CatVTON attention weights (`zhengchong/CatVTON`, mix-48k-1024) on SD-1.5 inpainting (`booksforcharlie/stable-diffusion-inpainting`), `stabilityai/sd-vae-ft-mse` VAE | CC BY-NC-SA 4.0 / CreativeML | garment rendering |
| SegFormer-B2 clothes parser (`mattmdjaga/segformer_b2_clothes`) | MIT | garment probability |
| pymatting, OpenCV (GrabCut), scikit-image, SciPy, NumPy, Pillow | MIT / Apache / BSD | matting, segmentation, colour science |
| PyTorch, diffusers, transformers, accelerate | BSD / Apache | inference runtime |
| Typer, Gradio | MIT / Apache | CLI and upload UI |

No paid APIs or services are used. Compute is a free Google Colab T4 GPU.

| Measured on a Colab T4 | |
|---|---|
| Rendering, 4 candidates × 50 steps at 768×1024 | 437–483 s per garment (~2 min per candidate) |
| Post-processing (parser, extraction, matting, QA, previews) | ~15–30 s |
| **Typical total** | **~8 min per garment**; `--seeds 42,123` halves it, at some risk on colour-unstable products like the polo |
| API cost | **$0** |

## Known limitations

- CatVTON's colour reliability varies by product: navy came out grey in 3 of 4 seeds. Multi-seed ranking handles this, but a product where every seed drifts will be flagged rather than fixed.
- The coverage fill keeps the base tee hidden when the render's silhouette is a few pixels narrow. Gaps wider than ~15 px are left visible and flagged instead of being invented.
- Accessories are outside what the try-on model was trained for, so they are best-effort and always flagged.
