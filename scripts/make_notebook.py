"""Generates notebooks/colab_run.ipynb (kept as code so the notebook stays reviewable in diffs)."""

import json
from pathlib import Path

HELPER = '''import subprocess, sys, os
def sh(cmd):
    """Run a shell command, stream its output, and FAIL THE CELL if it fails."""
    print(f"$ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"Command failed (exit {p.returncode}): {cmd}  -- see output above")
'''

cells = [
    ("md", "# Virtual Try-On — Colab / Kaggle runner\n**Colab:** Runtime → Change runtime type → **T4 GPU**. "
           "**Kaggle:** Settings → Accelerator **GPU T4 x2**, Internet **On**. Then run the cells.\n\n"
           "Generates the three required examples, shows the contact sheets, optionally launches the upload UI, "
           "and zips `outputs/` (including raw candidates, so post-processing can be replayed on a CPU machine).\n\n"
           "Any failure stops the run with a red cell — copy the last lines of its output."),
    ("code", HELPER + "\nsh('nvidia-smi --query-gpu=name,memory.total --format=csv')"),
    ("code", "REPO_URL = 'https://github.com/Sherry81/druids-test.git'\n"
             "BRANCH = 'main'\n"
             "# works on Google Colab and on Kaggle\n"
             "ROOT = '/kaggle/working/vton' if os.path.exists('/kaggle') else '/content/vton'\n"
             "if not os.path.exists(ROOT):\n"
             "    sh(f'git clone -b {BRANCH} {REPO_URL} {ROOT}')\n"
             "os.chdir(ROOT)\n"
             "sh(f'git fetch -q origin {BRANCH} && git reset -q --hard origin/{BRANCH} && git log --oneline -1')"),
    ("code", "sh('bash scripts/setup_gpu.sh')"),
    ("md", "## Required examples (short-sleeve top, zippered midlayer, shorts)\nFirst run downloads ~5 GB of weights."),
    ("code", "sh('python -u scripts/run_examples.py --out outputs')"),
    ("code", "from IPython.display import Image, display\nimport glob\n"
             "for p in sorted(glob.glob('outputs/*/preview/*_contact_sheet.png')):\n"
             "    print(p); display(Image(p, width=1400))\n"
             "for p in sorted(glob.glob('outputs/*/preview/*_zoom200.png')):\n"
             "    print(p); display(Image(p, width=900))"),
    ("md", "## Any product (CLI)"),
    ("code", "sh('vton run -p Mens_Virtual_Try_On_Assets/products/04_men_pants/olive_cargo.png -c trousers -m men_mannequin')"),
    ("md", "## Robustness sweep over every product (accessories are expected to be flagged `review`)"),
    ("code", "# sh('python -u scripts/run_examples.py --all --out outputs_all')"),
    ("md", "## Upload UI (public Gradio link) — remove the # to run; stop the cell when done"),
    ("code", "# sh('python -u app.py --share')"),
    ("md", "## Download results"),
    ("code", "n = len(glob.glob('outputs/*/*_mannequin.png'))\n"
             "assert n > 0, 'No outputs were produced - check the cells above'\n"
             "print(n, 'garments produced')\n"
             "sh('zip -qr outputs.zip outputs && ls -lh outputs.zip')\n"
             "try:\n"
             "    from google.colab import files; files.download('outputs.zip')\n"
             "except ImportError:\n"
             "    print('Not on Colab: download outputs.zip from the Output / file panel')"),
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
out.write_text(json.dumps(nb, indent=1), newline="\n")
print("wrote", out)
