"""Time one batched policy step in different number formats, and measure how
much the actions change.

Why: on Kaggle's T4 the policy takes ~3.5 s per step for a batch of 10, and
SmolVLA's weights are bfloat16, which the T4 has no fast hardware for. float32
(exact upcast of the same weights) and float16 (has T4 tensor cores, but a
smaller range than bfloat16) are candidates. A format change alters arithmetic
slightly, so we report the action difference too. (A plain float16 cast fails:
inputs stay float32. autocast_float16 lets PyTorch choose per operation.); a switch still needs a
re-run of the pilot before it is used for the study.

Usage: python -u scripts/bench_policy.py [--batch 10] [--reps 5]
"""

import argparse
import time

import numpy as np
import torch

from vla_audit.rollout import Runner

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, default=10)
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--task", type=int, default=7)
args = ap.parse_args()

r = Runner("HuggingFaceVLA/smolvla_libero")
pool = r._env_pool(args.task, args.batch)
obs_list = []
for i, (env, _) in enumerate(pool):
    env.init_state_id = i
    obs, _ = env.reset(seed=i)
    obs_list.append(obs)
instr = [r.specs[args.task].language] * args.batch
gens = [torch.Generator().manual_seed(i) for i in range(args.batch)]
noise = r._noise(gens)  # same noise for every variant


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run():
    r.policy.reset()  # empty the action queue: every call runs full inference
    return r._act(obs_list, instr, noise.clone())


ref = None
# Yardstick: how much do actions move with only a different noise seed? (bf16)
r.policy.reset()
alt = r._act(obs_list, instr, r._noise([torch.Generator().manual_seed(10_000 + i)
                                        for i in range(args.batch)]))
alt_ref = run()
d = np.abs(alt - alt_ref)
print(f"{'(noise seed only)':17s}   yardstick          "
      f"max|dA| = {d.max():.4f}  mean|dA| = {d.mean():.4f}", flush=True)
variants = ["checkpoint(bf16)", "float32"] + (["autocast_float16"] if torch.cuda.is_available() else [])
for name in variants:
    # bf16 -> float32 is an exact upcast, so the order of variants loses nothing
    if name == "float32":
        r.policy.to(torch.float32)
    if name == "autocast_float16":
        r.autocast = torch.float16  # weights stay float32
    try:
        a = run()  # warm-up (kernel selection, caches)
        sync()
        t = []
        for _ in range(args.reps):
            tic = time.perf_counter()
            a = run()
            sync()
            t.append(time.perf_counter() - tic)
        bad = not np.isfinite(a).all()
        if ref is None:
            ref = a
        d = np.abs(a - ref)
        print(f"{name:17s} {np.median(t):6.2f} s/step (batch {args.batch})  "
              f"max|dA| vs bf16 = {d.max():.4f}  mean|dA| = {d.mean():.4f}"
              + ("  NON-FINITE ACTIONS" if bad else ""), flush=True)
    except Exception as e:  # e.g. a kernel without support for this dtype
        print(f"{name:17s} FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)
r.close()
