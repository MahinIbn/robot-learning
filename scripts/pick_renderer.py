"""Find a MuJoCo offscreen renderer that works on this machine.

LIBERO renders camera images with MuJoCo. Headless machines have two options:
  egl    - GPU rendering; needs NVIDIA's EGL driver inside the container
  osmesa - CPU (software) rendering; slower but works almost everywhere
Some containers (e.g. Kaggle) ship CUDA but not the EGL driver, and then
building an env segfaults. Each backend is tried in a *subprocess*, so a crash
only kills the test, not the caller. Prints the chosen backend on the last line.

Usage:  python scripts/pick_renderer.py      ->  last line "RENDERER=<name>"
"""

import os
import subprocess
import sys

TEST = r"""
import numpy as np
from lerobot.envs.libero import LiberoEnv
from vla_audit.goals import SUITE, load_suite
env = LiberoEnv(load_suite(), 0, SUITE, obs_type="pixels_agent_pos", init_states=True)
obs, _ = env.reset(seed=0)
def images(t):
    if isinstance(t, dict):
        for v in t.values():
            yield from images(v)
    elif isinstance(t, np.ndarray) and t.ndim == 3:
        yield t
imgs = list(images(obs))
assert imgs and all(i.std() > 0 for i in imgs), "no or blank images"
print("ok", [i.shape for i in imgs])
env.close()
"""

for backend in ["egl", "osmesa"]:
    # MPLBACKEND=Agg: Jupyter exports its own plotting backend, which this
    # environment doesn't have; matplotlib (imported by LIBERO) then refuses to load.
    env = dict(os.environ, MUJOCO_GL=backend, PYOPENGL_PLATFORM=backend, MPLBACKEND="Agg")
    try:
        # -X faulthandler: on a segfault, print the Python stack to show where it died
        p = subprocess.run([sys.executable, "-X", "faulthandler", "-c", TEST], env=env,
                           capture_output=True, text=True, timeout=600)
        ok = p.returncode == 0 and "ok" in p.stdout
        err = [l for l in p.stderr.splitlines() if l.strip() and "warn" not in l.lower()]
        detail = p.stdout.strip().splitlines()[-1:] if ok else err[-12:]
        print(f"{backend:7s} exit={p.returncode}  {'WORKS' if ok else 'FAILS'}")
        print("   " + "\n   ".join(detail))
    except subprocess.TimeoutExpired:
        ok = False
        print(f"{backend:7s} timed out")
    if ok:
        print(f"RENDERER={backend}")
        sys.exit(0)
print("RENDERER=none")
sys.exit(1)
