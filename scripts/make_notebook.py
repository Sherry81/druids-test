"""Generates notebooks/colab_run.ipynb (kept as code so the notebook stays reviewable in diffs)."""

import json
from pathlib import Path

cells = [
    ("md", "# Virtual Try-On — Colab runner\nRuntime → Change runtime type → **T4 GPU**. Then run all cells.\n\n"
           "Generates the three required examples, shows the contact sheets, optionally launches the upload UI, "
           "and zips `outputs/` (including raw candidates, so post-processing can be replayed on a CPU machine)."),
    ("code", "!nvidia-smi --query-gpu=name,memory.total --format=csv"),
    ("code", "REPO_URL = 'https://github.com/Sherry81/druids-test.git'  # private repo? use https://<token>@github.com/...\n"
             "BRANCH = 'main'\n"
             "import os\n"
             "if not os.path.exists('/content/vton'):\n"
             "    !git clone -b $BRANCH $REPO_URL /content/vton\n"
             "%cd /content/vton\n"
             "!git pull -q"),
    ("code", "!bash scripts/setup_gpu.sh"),
    ("md", "## Required examples (short-sleeve top, zippered midlayer, shorts)\nFirst run downloads ~5 GB of weights."),
    ("code", "!python scripts/run_examples.py --out outputs"),
    ("code", "from IPython.display import Image, display\nimport glob\n"
             "for p in sorted(glob.glob('outputs/*/preview/*_contact_sheet.png')):\n"
             "    print(p); display(Image(p, width=1400))\n"
             "for p in sorted(glob.glob('outputs/*/preview/*_zoom200.png')):\n"
             "    print(p); display(Image(p, width=900))"),
    ("md", "## Any product (CLI)"),
    ("code", "!vton run -p Mens_Virtual_Try_On_Assets/products/04_men_pants/olive_cargo.png -c trousers -m men_mannequin"),
    ("md", "## Robustness sweep over every product (accessories are expected to be flagged `review`)"),
    ("code", "# !python scripts/run_examples.py --all --out outputs_all"),
    ("md", "## Upload UI (public Gradio link)"),
    ("code", "# !python app.py --share"),
    ("md", "## Download results"),
    ("code", "!zip -qr outputs.zip outputs\nfrom google.colab import files\nfiles.download('outputs.zip')"),
]

nb = {
    "nbformat": 4, "nbformat_minor": 5,
    "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"}, "kernelspec": {"name": "python3", "display_name": "Python 3"}},
    "cells": [],
}
for i, (kind, src) in enumerate(cells):
    c = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {}, "id": f"c{i}",
         "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    nb["cells"].append(c)
out = Path(__file__).resolve().parents[1] / "notebooks" / "colab_run.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
