"""Run scripts/run_eval.py as one process per GPU, splitting the work.

Each process gets --shard i --num-shards N --device cuda:i and writes its own
log (LOG.shard<i>), episodes and timing files. The work is split by whole
(scene, instruction) groups, so no episode runs twice. All GPUs must be the
same model: numerics, and therefore actions, depend on the GPU type.

Usage:
  python -u scripts/run_shards.py --log /kaggle/working/run.log -- --condition standard --out OUT
Prints each shard's exit code and log tail; exits non-zero if any shard failed.
"""

import argparse
import subprocess
import sys

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True)
ap.add_argument("--gpus", type=int, default=None, help="default: all visible GPUs")
ap.add_argument("--tail", type=int, default=15)
ap.add_argument("rest", nargs=argparse.REMAINDER)
args = ap.parse_args()
rest = args.rest[1:] if args.rest[:1] == ["--"] else args.rest

n = args.gpus or max(torch.cuda.device_count(), 1)
names = {torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())}
assert len(names) <= 1, f"mixed GPU types {names}: actions would differ between shards"
print(f"running {n} shard(s) on {names or {'cpu'}}", flush=True)

procs = []
for i in range(n):
    cmd = [sys.executable, "-u", "scripts/run_eval.py", *rest, "--num-shards", str(n), "--shard", str(i)]
    if torch.cuda.is_available():
        cmd += ["--device", f"cuda:{i}"]
    log = open(f"{args.log}.shard{i}", "w")
    procs.append((i, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))

failed = False
for i, p, log in procs:
    code = p.wait()
    log.close()
    failed |= code != 0
    lines = [l.rstrip() for l in open(f"{args.log}.shard{i}") if "warn" not in l.lower()]
    print(f"--- shard {i}: exit code {code} (0 = ok; full log {args.log}.shard{i})")
    print("\n".join(lines[-args.tail:]), flush=True)
sys.exit(1 if failed else 0)
