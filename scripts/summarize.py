"""Summarize one condition's episodes: success with 95% CIs, per-task table,
outcome types, episode lengths, and the compute it took.

Usage: python scripts/summarize.py OUT_DIR [--condition standard] [--model-tag smolvla]
  OUT_DIR is the folder holding <model_tag>/episodes*.jsonl (e.g. the unzipped outputs/).
"""

import argparse
import glob
import json
from collections import Counter

import numpy as np

from vla_audit.stats import wilson_ci

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--condition", default="standard")
ap.add_argument("--model-tag", default="smolvla")
ap.add_argument("--reference", type=float, default=0.91, help="published success rate (H1)")
args = ap.parse_args()

d = f"{args.out}/{args.model_tag}"
recs = [json.loads(l) for f in sorted(glob.glob(f"{d}/episodes*.jsonl")) for l in open(f) if l.strip()]
recs = [r for r in recs if r["condition"] == args.condition]
keys = [r["key"] for r in recs]
assert len(keys) == len(set(keys)), "duplicate episodes"
n = len(recs)
k = sum(r["success"] for r in recs)
lo, hi = wilson_ci(k, n)
print(f"{args.condition}: {k}/{n} = {k/n:.1%}  (Wilson 95% CI {lo:.1%} to {hi:.1%})")
# Within one condition each (task, init state) appears once, so episodes are
# independent and the Wilson interval applies (cluster bootstrap is for cross-condition stats).
ref = args.reference
print(f"  H1 band: {ref - 0.05:.0%} to {ref + 0.05:.0%} (reference {ref:.0%}) -> "
      + ("INSIDE" if ref - 0.05 <= k / n <= ref + 0.05 else "OUTSIDE"))

print("\nper task: success (95% CI) | outcomes | median steps when successful")
for t in sorted({r["init_task"] for r in recs}):
    rt = [r for r in recs if r["init_task"] == t]
    kt = sum(r["success"] for r in rt)
    lo, hi = wilson_ci(kt, len(rt))
    oc = Counter(r["outcome"] for r in rt)
    ok_steps = [r["steps"] for r in rt if r["success"]]
    print(f"  task {t}: {kt:2d}/{len(rt)} = {kt/len(rt):5.1%} ({lo:5.1%}-{hi:5.1%})  "
          f"{dict(oc)}  {int(np.median(ok_steps)) if ok_steps else '-'}  | {rt[0]['instruction']}")

print("\noutcome types:", dict(Counter(r["outcome"] for r in recs)))
wrong = [r for r in recs if r["outcome"].startswith("task_") or r["outcome"] == "multiple"]
for r in wrong:
    print(f"  wrong goal: {r['key']} -> {r['outcome']} (first hits {r['first_hit']})")
t0 = sum(any(r["goals_true_at_t0"]) for r in recs)
print(f"episodes with some goal already true at t0 (excluded from wrong-goal counts): {t0}")

tm = [json.loads(l) for f in sorted(glob.glob(f"{d}/timing*.jsonl")) for l in open(f) if l.strip()]
if tm:
    parts = ["env_build", "reset", "policy", "sim_step", "obs_format", "goal_check"]
    tot = {p: sum(x[p] for x in tm) for p in parts}
    print(f"\ncompute (all shards, may include earlier runs in this folder): "
          f"{sum(tot.values())/3600:.1f} process-hours; "
          + ", ".join(f"{p} {v/3600:.1f}h" for p, v in tot.items() if v > 60))
