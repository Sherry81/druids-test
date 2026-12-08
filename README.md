# Virtual Try-On Image Automation

This workflow turns a flat-lay apparel photo into two pixel-aligned PNGs at the mannequin reference's native size:

| Output | What it is |
|---|---|
| `<product-color>_mannequin.png` | The garment worn on the selected mannequin. Pose, proportions and framing are untouched. |
| `<product-color>_transparent.png` | The same rendered garment on a true alpha canvas. Every fully opaque pixel is bit-identical to the mannequin PNG. |

**Completed examples are in [examples/](examples/)**: a short-sleeve polo, a zippered half-zip, shorts, and bonus cargo trousers. Each has the product photo, mannequin reference, both PNGs, an overlay on the original base, light/dark/checker previews, 200% edge crops and a QA report. [WRITEUP.md](WRITEUP.md) explains the approach, the difficult case, the models, timing and cost.

Only free and open models are used, so there are no API costs. Generation needs a CUDA GPU; a free Colab or Kaggle T4 is enough. Everything else (validation, fit planning, matting, compositing, QA, previews) runs on CPU.

## How it works

```
product photo ─► validate ─► segment flat-lay ─► measure shape (sleeve, length/width ratios)
                                                          │
mannequin id ─► cached masks + landmarks ─────────────────┴─► fit plan (repaint mask + 3:4 crop)
                                                                          │
                  CatVTON on a high-res crop × N seeds  ◄─────────────────┘
                                   │
     per candidate: parser + product-colour + change-vs-base ─► GrabCut ─► QA score ─► best
                                   │
     closed-form matte + foreground decontamination (render resolution)
                                   │  area-downsample (premultiplied) into the canvas
                                   ▼
     transparent = RGBA(F, A)      mannequin = F·A + base·(1−A)  (+ contact shadow outside garment)
                                   │
                    QA report + flags + previews (overlay, light/dark/checker, 200% crops)
```

The mannequin PNG is never the raw diffusion image. It is the original reference with the extracted garment layer composited on top. That makes alignment exact by construction:
- The canvas size and all non-garment pixels come straight from the reference.
- Overlaying the transparent PNG on the base at (0, 0) reproduces the mannequin PNG.

`WRITEUP.md` covers the reasoning, the difficult cases and the measured numbers.

## Setup

### GPU (Colab, recommended)
1. Open [notebooks/colab_run.ipynb](notebooks/colab_run.ipynb) in Colab.
2. Choose the **T4 GPU** runtime.
3. Run all cells.

The notebook clones this repo, runs `scripts/setup_gpu.sh`, generates the three required examples, and can launch the upload UI with a public link.

### Any CUDA machine
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
bash scripts/setup_gpu.sh                             # deps + CatVTON source; weights download on first run
```

### CPU only
This setup covers post-processing, tests and replaying renders made elsewhere:
```bash
pip install -r requirements.txt && pip install -e .
# optional semantic parser on CPU:
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install "transformers>=4.44,<5"
```

## Usage

```bash
# one garment (category is inferred from the path if omitted)
vton run --product Mens_Virtual_Try_On_Assets/products/01_men_polo/midnight_pique.png \
         --mannequin men_mannequin --category polo
# -> outputs/men-polo-midnight-pique/men-polo-midnight-pique_{mannequin,transparent}.png

# optional detail views, explicit name, fit overrides
vton run -p front.jpg -d zip_detail.jpg -c midlayer --name men-halfzip-burgundy --sleeve long

# the three required examples / every product in the pack
python scripts/run_examples.py
python scripts/run_examples.py --all --out outputs_all

# upload UI
python app.py            # add --share for a public link (Colab)

# validate files only
vton check a.png b.webp

# mannequins
vton mannequin list
vton mannequin add path/to/new_mannequin.png --id women_mannequin   # builds + caches masks, writes debug.png
```

To re-run post-processing on CPU against renders made on a GPU (the run folder keeps the raw `candidates/`):
```bash
vton run -p .../midnight_pique.png -c polo --backend replay --replay-dir outputs/men-polo-midnight-pique
```

### Output folder
```
outputs/<name>/
  <name>_mannequin.png, <name>_transparent.png      deliverables (native reference size)
  report.json                                        status pass|review, flags, metrics, timings
  preview/  overlay_on_base, on_white, on_black, on_checker, zoom200 (neck/cuff/hem at 200%), contact_sheet
  candidates/ seed_*.png + candidates.json           raw renders (replayable)
  debug/    fit_mask, render_full, garment_prob_gen, hard_mask_gen, alpha_gen, person_crop, garment_input
```

### Exit codes and errors
| code | kind | example |
|---|---|---|
| 2 | `unsupported_file` | `.webp`, `.gif`, or a BMP renamed to `.png` |
| 3 | `unreadable_file` | corrupt or truncated JPEG/PNG, empty file |
| 4 | `invalid_input` | image < 256 px, blank image, unknown category, nothing separable from the background |
| 5 | `mannequin_not_found` | unknown mannequin id (the message lists the available ones) |
| 6 | `backend_unavailable` | no CUDA GPU, CatVTON not installed |

Weak sources (<512 px, blurry, low contrast against the background, garment cut off by the frame) are not rejected. They are processed, and the report is marked `review` with the reason.

## Environment variables
| variable | default | purpose |
|---|---|---|
| `CATVTON_DIR` | `third_party/CatVTON` | CatVTON source checkout |
| `CATVTON_BASE` | `booksforcharlie/stable-diffusion-inpainting` | SD-1.5 inpainting base weights (HF hub) |
| `CATVTON_ATTN` | `zhengchong/CatVTON` | CatVTON attention weights (HF hub) |
| `VTON_PARSER` | `mattmdjaga/segformer_b2_clothes` | clothes parser used in extraction |
| `HF_HOME` | HF default | model cache location |

No API keys are needed.

## Models and licences
| component | licence | role |
|---|---|---|
| CatVTON (SD-1.5 inpainting + CatVTON attention) | CC BY-NC-SA 4.0 (weights) | garment rendering on the mannequin |
| SegFormer-B2 clothes (`mattmdjaga/segformer_b2_clothes`) | MIT | garment probability during extraction |
| pymatting (closed-form matting, ML foreground estimation) | MIT | sub-pixel alpha and edge decontamination |
| OpenCV GrabCut, scikit-image | Apache-2.0 / BSD | segmentation and colour science |

Several of the model weights are licensed for non-commercial use only, which is fine for this assessment. Swapping the backend is a single class in `vton/backends/`.

## Tests
```bash
pytest -q
```
The suite covers input errors, the mannequin cache and landmarks, fit plans, and the alignment guarantees on written files. It uses a non-generative test backend, so it runs on CPU.
