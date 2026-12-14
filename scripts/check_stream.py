"""Equivalence check: continuous batching (run_stream) must give every episode
exactly the same actions as fixed batches (run_batch).

Three episodes, 2 lanes, with per-episode step limits so lanes refill at
different times:
  calls 1-2: [e0, e1]   e0 ends after 2 steps; e2 starts in lane 0
  calls 3-4: [e2, e1]   e1 ends after 4 steps; lane 1 becomes filler
  call  5  : [e2, --]   e2 ends after 3 steps
References: run_batch([e0, e1], 4 steps) for e0 and e1; run_batch([e2, e1], 3) for e2.
Every max|dA| must be exactly 0.

Usage: python -u scripts/check_stream.py [task]
"""

import sys

import numpy as np

from vla_audit.conditions import Episode, episode_seed
from vla_audit.goals import load_task_specs
from vla_audit.rollout import Runner

t = int(sys.argv[1]) if len(sys.argv) > 1 else 7
lang = load_task_specs()[t].language
e0, e1, e2 = (Episode("check", t, i, lang, t, episode_seed(t, i)) for i in range(3))
limits = {e0.key: 2, e1.key: 4, e2.key: 3}

r = Runner("HuggingFaceVLA/smolvla_libero")
stream = {ep.key: res.actions for ep, res, _ in r.run_stream([e0, e1, e2], 2, limits=limits)}
print("stream policy calls:", r.timing["policy_calls"], "(expected 5)")
ref01 = r.run_batch([e0, e1], 4)
ref2 = r.run_batch([e2, e1], 3)
refs = {e0.key: ref01[0][0].actions[:2], e1.key: ref01[1][0].actions, e2.key: ref2[0][0].actions}
worst = 0.0
for k, a in stream.items():
    d = float(np.abs(a - refs[k]).max()) if a.shape == refs[k].shape else float("inf")
    worst = max(worst, d)
    print(f"{k:28s} steps {len(a)}  max|dA| = {d}")
print("PASS" if worst == 0.0 else "FAIL", "(all must be exactly 0)")
r.close()
