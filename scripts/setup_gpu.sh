#!/usr/bin/env bash
# One-time GPU setup: python deps + CatVTON source (weights download on first run from the HF hub).
set -euo pipefail
cd "$(dirname "$0")/.."

python -m pip install -q -r requirements.txt -r requirements-gpu.txt
python -m pip install -q -e .

# CatVTON source, pinned for reproducibility
CATVTON_REF="${CATVTON_REF:-main}"
if [ ! -d third_party/CatVTON ]; then
  git clone --depth 50 https://github.com/Zheng-Chong/CatVTON.git third_party/CatVTON
fi
git -C third_party/CatVTON checkout -q "$CATVTON_REF"
echo "CatVTON at $(git -C third_party/CatVTON rev-parse --short HEAD)"

python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
PY
