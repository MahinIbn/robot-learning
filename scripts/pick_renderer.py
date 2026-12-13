"""Find a MuJoCo offscreen renderer that works on this machine.

LIBERO renders camera images with MuJoCo. Headless machines have two options:
  osmesa - CPU (software) rendering; slower but works almost everywhere
  egl    - GPU rendering; needs NVIDIA's EGL driver inside the container
On Kaggle, EGL segfaulted under Python 3.13 and hung for over an hour under
Python 3.10 (probably stuck inside the driver, where even a kill signal may not
land). So the default is to try only osmesa; pass --try-egl to test EGL first.

Each backend is tested in a separate process with its own session, output
written to a file (not a pipe), and a hard timeout. A crash or hang therefore
cannot block the caller: on timeout we kill the process group and move on.

Usage:  python -u scripts/pick_renderer.py [--try-egl] [--out FILE]
Prints progress live; the last line is "RENDERER=<name>" (also written to --out).
"""

import argparse
import os
import signal
import subprocess
import sys
import tempfile
import time

TEST = r"""
import numpy as np
from lerobot.envs.libero import LiberoEnv
from vla_audit.goals import SUITE, load_suite
print("building env", flush=True)
env = LiberoEnv(load_suite(), 0, SUITE, obs_type="pixels_agent_pos", init_states=True)
print("resetting", flush=True)
obs, _ = env.reset(seed=0)
def images(t):
    if isinstance(t, dict):
        for v in t.values():
            yield from images(v)
    elif isinstance(t, np.ndarray) and t.ndim == 3:
        yield t
imgs = list(images(obs))
assert imgs and all(i.std() > 0 for i in imgs), "no or blank images"
print("ok", [i.shape for i in imgs], flush=True)
env.close()
"""

ap = argparse.ArgumentParser()
ap.add_argument("--try-egl", action="store_true")
ap.add_argument("--timeout", type=int, default=300)
ap.add_argument("--out")
args = ap.parse_args()

backends = (["egl"] if args.try_egl else []) + ["osmesa"]
chosen = "none"
for backend in backends:
    print(f"testing {backend} (timeout {args.timeout}s) ...", flush=True)
    # MPLBACKEND=Agg: Jupyter exports its own plotting backend, which this
    # environment doesn't have; matplotlib (imported by LIBERO) then refuses to load.
    env = dict(os.environ, MUJOCO_GL=backend, PYOPENGL_PLATFORM=backend, MPLBACKEND="Agg")
    log = tempfile.NamedTemporaryFile("w+", suffix=f"_{backend}.log", delete=False)
    t0 = time.time()
    # -X faulthandler: on a segfault, print the Python stack to show where it died
    p = subprocess.Popen([sys.executable, "-X", "faulthandler", "-c", TEST], env=env,
                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True)
    try:
        code = p.wait(timeout=args.timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        code = "timeout"
    log.seek(0)
    lines = [l.rstrip() for l in log.read().splitlines() if l.strip() and "warn" not in l.lower()]
    ok = code == 0 and any(l.startswith("ok") for l in lines)
    print(f"{backend:7s} {'WORKS' if ok else 'FAILS'}  exit={code}  {time.time() - t0:.0f}s  log={log.name}")
    print("   " + "\n   ".join(lines[-3:] if ok else lines[-12:]), flush=True)
    if ok:
        chosen = backend
        break

if args.out:
    with open(args.out, "w") as f:
        f.write(chosen)
print(f"RENDERER={chosen}")
sys.exit(0 if chosen != "none" else 1)
