#!/usr/bin/env bash
# Environment setup inside a Kaggle (or Colab) GPU notebook.
#
# Kaggle's system Python is 3.13; the LIBERO/robosuite simulator stack segfaults
# there when an env is built (with both EGL and OSMesa rendering). So we build an
# isolated Python 3.10 environment that matches the tested local setup
# (python 3.10, lerobot 0.4.4, torch 2.10, mujoco 3.3.7, robosuite 1.4.0),
# with a CUDA build of torch for the GPU.
#
# Afterwards, put $VENV/bin first on PATH so `python` means this environment.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${VENV:-/root/lerobot-venv}"   # outside /kaggle/working, so not saved as output

(apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libosmesa6 libosmesa6-dev ffmpeg linux-libc-dev build-essential) >/dev/null 2>&1 \
  || echo "WARNING: apt-get failed; rendering libraries may be missing"
pip install -q uv

if [ ! -x "$VENV/bin/python" ]; then
  uv venv -q --python 3.10 "$VENV"     # uv downloads a standalone Python 3.10
fi
# Pinned: the harness uses LeRobot internals (LiberoEnv config, processors) that
# were renamed in later releases. 0.4.4 is the version the harness was tested on.
# torch 2.10 from the CUDA 12.6 index (supports the T4 / P100 and Kaggle's driver).
uv pip install -q --python "$VENV/bin/python" --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu126 \
  "torch==2.10.0" "lerobot[libero,smolvla]==0.4.4"
uv pip install -q --python "$VENV/bin/python" -e "$REPO_DIR"

"$VENV/bin/python" - <<'EOF'
import importlib.metadata as md, platform, torch
print("python", platform.python_version(), "| lerobot", md.version("lerobot"),
      "| torch", torch.__version__, "| mujoco", md.version("mujoco"),
      "| cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
EOF
