"""Simple upload UI (Gradio): product photo(s) + mannequin choice -> both PNGs, overlay, QA report.

    python app.py            # local
    python app.py --share    # public link (e.g. from Colab)
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import gradio as gr

from vton.categories import CATEGORIES
from vton.errors import VTONError
from vton.mannequin import list_mannequins, load_mannequin
from vton.pipeline import RunConfig, guess_category, run

OUT = Path("outputs/ui")


def generate(product, details, mannequin, category, name, seeds, steps, backend):
    if not product:
        raise gr.Error("Upload a front-view product photo (JPEG or PNG)")
    tmp = Path(tempfile.mkdtemp())
    # keep the uploaded filename so names/categories can be derived from it
    prod_path = tmp / Path(product).name
    shutil.copy(product, prod_path)
    detail_paths = [str(Path(d)) for d in (details or [])]
    cat = None if category == "auto" else category
    if cat is None and not guess_category(str(prod_path)):
        raise gr.Error("Could not infer the category from the file name; please choose one")
    cfg = RunConfig(product=str(prod_path), details=detail_paths, mannequin=mannequin, category=cat,
                    name=name or None, out_dir=str(OUT), backend=backend,
                    seeds=[int(s) for s in seeds.split(",") if s.strip()], steps=int(steps))
    logs = []
    try:
        rep = run(cfg, log=logs.append)
    except VTONError as e:
        raise gr.Error(f"[{e.kind}] {e}")
    o = rep["outputs"]
    status = f"**{rep['status'].upper()}**" + ("" if not rep["flags"] else "\n\n" + "\n".join(f"- {f}" for f in rep["flags"]))
    return (o["mannequin"], o["transparent"], o["previews"]["overlay_on_base"], o["previews"]["on_black"],
            o["previews"].get("zoom200"), status, json.dumps(rep, indent=2), [o["mannequin"], o["transparent"]])


def mannequin_preview(mid):
    return str(load_mannequin(mid).root / "reference.png")


def build():
    mans = list_mannequins()
    with gr.Blocks(title="Virtual Try-On") as demo:
        gr.Markdown("## Virtual try-on\nUpload a front-view product photo, pick a mannequin, generate.")
        with gr.Row():
            with gr.Column(scale=1):
                product = gr.Image(type="filepath", label="Product photo (front view)")
                details = gr.File(file_count="multiple", file_types=[".jpg", ".jpeg", ".png"], label="Detail views (optional)")
                mannequin = gr.Dropdown(mans, value=mans[0] if mans else None, label="Mannequin")
                mprev = gr.Image(label="Mannequin reference", interactive=False, height=320)
                category = gr.Dropdown(["auto", *CATEGORIES], value="auto", label="Category")
                name = gr.Textbox(label="Output name (product-color)", placeholder="men-polo-midnight-pique")
                with gr.Accordion("Advanced", open=False):
                    seeds = gr.Textbox("42,7,123,2024", label="Seeds (one candidate each)")
                    steps = gr.Slider(20, 75, 50, step=1, label="Steps")
                    backend = gr.Dropdown(["catvton", "warp"], value="catvton", label="Backend")
                btn = gr.Button("Generate", variant="primary")
            with gr.Column(scale=2):
                status = gr.Markdown()
                with gr.Row():
                    man_out = gr.Image(label="Mannequin PNG", format="png")
                    trans_out = gr.Image(label="Transparent PNG", format="png", image_mode="RGBA")
                with gr.Row():
                    ov_out = gr.Image(label="Transparent layer over original base (no resize/offset)")
                    blk_out = gr.Image(label="Transparent layer on black")
                zoom_out = gr.Image(label="200% edge crops")
                files = gr.File(label="Download PNGs")
                report = gr.Code(language="json", label="QA report")
        mannequin.change(mannequin_preview, mannequin, mprev)
        demo.load(mannequin_preview, mannequin, mprev)
        btn.click(generate, [product, details, mannequin, category, name, seeds, steps, backend],
                  [man_out, trans_out, ov_out, blk_out, zoom_out, status, report, files])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build().launch(share=a.share, server_port=a.port)
