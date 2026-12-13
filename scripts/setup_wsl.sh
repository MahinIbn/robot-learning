#!/usr/bin/env bash
# One-time environment setup for local (CPU) smoke tests on Linux / WSL2.
# Full evaluation runs happen on Kaggle (see notebooks/kaggle_eval.ipynb).
set -euo pipefail

ENV_DIR="${ENV_DIR:-$HOME/envs/lerobot}"
export PATH="$HOME/.local/bin:$PATH"

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# Headless MuJoCo rendering (OSMesa works without a GPU; EGL needs one).
if ! dpkg -s libosmesa6 >/dev/null 2>&1; then
  echo "NOTE: if rendering fails, run: sudo apt-get install -y libosmesa6 libgl1 libglfw3"
fi

[ -d "$ENV_DIR" ] || uv venv --python 3.10 "$ENV_DIR"
# shellcheck disable=SC1091
source "$ENV_DIR/bin/activate"

uv pip install --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  "lerobot[libero,smolvla]==0.4.4"

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
uv pip install -e "$REPO_DIR[dev]"

python - <<'EOF'
import importlib.metadata as md
import torch
print("lerobot", md.version("lerobot"), "| torch", torch.__version__)
EOF
