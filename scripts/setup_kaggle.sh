#!/usr/bin/env bash
# Environment setup inside a Kaggle (or Colab) GPU notebook.
# Usage in a notebook cell:
#   !git clone https://github.com/<you>/<repo>.git && bash <repo>/scripts/setup_kaggle.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"

(apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libosmesa6-dev ffmpeg) >/dev/null 2>&1 || true
pip install -q uv
# Kaggle images ship a CUDA torch; keep it, install the rest around it.
# Pinned: the harness uses LeRobot internals (LiberoEnv config, processors) that
# were renamed in later releases. 0.4.4 is the version the harness was tested on.
uv pip install --system -q "lerobot[libero,smolvla]==0.4.4"
uv pip install --system -q -e "$REPO_DIR"

export MUJOCO_GL=egl
python - <<'EOF'
import importlib.metadata as md, torch
print("lerobot", md.version("lerobot"), "| torch", torch.__version__,
      "| cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
EOF
