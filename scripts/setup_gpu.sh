#!/usr/bin/env bash
# One-time GPU setup: CatVTON source + python deps (weights download on first run from the HF hub).
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== [1/3] CatVTON source"
CATVTON_REF="${CATVTON_REF:-main}"
if [ ! -f third_party/CatVTON/model/pipeline.py ]; then
  rm -rf third_party/CatVTON
  mkdir -p third_party
  git clone --depth 50 https://github.com/Zheng-Chong/CatVTON.git third_party/CatVTON
fi
git -C third_party/CatVTON checkout -q "$CATVTON_REF" || echo "warning: could not checkout $CATVTON_REF, using default branch"
echo "CatVTON at $(git -C third_party/CatVTON rev-parse --short HEAD)"

echo "== [2/3] python dependencies"
# On Colab keep the preinstalled numpy/torch; only add what is missing.
python -m pip install -q opencv-python-headless scikit-image pymatting typer rich pytest
python -m pip install -q -r requirements-gpu.txt
python -m pip install -q --no-deps -e .

echo "== [3/3] sanity check"
python - <<'PY'
import torch, diffusers, transformers, pymatting, cv2, vton
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("diffusers", diffusers.__version__, "| transformers", transformers.__version__)
import sys; sys.path.insert(0, "third_party/CatVTON")
from model.pipeline import CatVTONPipeline  # noqa: F401
print("CatVTON pipeline import OK")
PY
echo "== setup complete"
