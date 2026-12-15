"""Can one batch mix instructions of different token lengths without changing
any episode's actions?

SmolVLA pads instructions to the longest one in the batch
(pad_language_to="longest"). Padded positions are masked out, but a longer
padded sequence changes the shapes of the matrix multiplications, and that can
change rounding. If episode A's actions are bit-identical whether its batch
partner has the same instruction or the *longest* one, groups can be formed per
scene instead of per (scene, instruction), so slots can refill in the swap and
paraphrase conditions too.

Usage: python -u scripts/check_mixing.py [steps] [scene]
"""

import sys

import numpy as np

from vla_audit.conditions import Episode, episode_seed
from vla_audit.goals import load_task_specs
from vla_audit.rollout import Runner

steps = int(sys.argv[1]) if len(sys.argv) > 1 else 3
scene = int(sys.argv[2]) if len(sys.argv) > 2 else 1
specs = load_task_specs()

r = Runner("HuggingFaceVLA/smolvla_libero")
tok = r.policy.model.vlm_with_expert.processor.tokenizer
lens = {s.task_id: len(tok(s.language + "\n")["input_ids"]) for s in specs}
for s in specs:
    print(f"task {s.task_id}: {lens[s.task_id]:2d} tokens  {s.language}")
short = min(lens, key=lens.get)
long_ = max(lens, key=lens.get)
print(f"shortest = task {short} ({lens[short]}), longest = task {long_} ({lens[long_]})")

A = Episode("check", scene, 0, specs[short].language, short, episode_seed(scene, 0))
C = Episode("check", scene, 1, specs[short].language, short, episode_seed(scene, 1))  # same instr
B = Episode("check", scene, 1, specs[long_].language, long_, episode_seed(scene, 1))  # longest instr
a_same = r.run_batch([A, C], steps)[0][0].actions
a_long = r.run_batch([A, B], steps)[0][0].actions
d = float(np.abs(a_same - a_long).max())
print(f"A with same-instruction partner vs longest-instruction partner: max|dA| = {d}")
print("MIXING SAFE (bit-identical)" if d == 0.0 else "MIXING CHANGES ACTIONS: keep groups per instruction")
r.close()
