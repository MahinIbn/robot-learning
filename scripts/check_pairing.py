"""Determinism check: an episode's actions must not depend on batch composition.

Runs episode A alone, then A batched with a *different-instruction* episode B,
then A again alone, for a few steps, and reports max |action difference|.
Run once per machine/GPU type; report the numbers in the write-up.
"""

import sys

import numpy as np

from vla_audit.conditions import Episode, episode_seed
from vla_audit.goals import load_task_specs
from vla_audit.rollout import Runner

steps = int(sys.argv[1]) if len(sys.argv) > 1 else 3
dtype = sys.argv[2] if len(sys.argv) > 2 else None  # as run_eval --dtype
dtype = None if dtype == "checkpoint" else dtype
lang = [s.language for s in load_task_specs()]
A = Episode("check", 1, 0, lang[1], 1, episode_seed(1, 0))
B = Episode("check", 1, 1, lang[8], 8, episode_seed(1, 1))   # different instruction
C = Episode("check", 1, 2, lang[1], 1, episode_seed(1, 2))   # same instruction, other init

r = Runner("HuggingFaceVLA/smolvla_libero", dtype=dtype)
print("dtype =", dtype or "checkpoint (bf16)",
      "| pad_language_to =", getattr(r.cfg, "pad_language_to", None),
      "| tokenizer_max_length =", getattr(r.cfg, "tokenizer_max_length", None))
a_alone = r.run_batch([A], steps)[0][0].actions
a_again = r.run_batch([A], steps)[0][0].actions
a_same_instr = r.run_batch([A, C], steps)[0][0].actions
a_mixed_instr = r.run_batch([A, B], steps)[0][0].actions
print("repeat run              max|dA| =", float(np.abs(a_alone - a_again).max()))
print("batched, same instr     max|dA| =", float(np.abs(a_alone - a_same_instr).max()))
print("batched, mixed instr    max|dA| =", float(np.abs(a_alone - a_mixed_instr).max()))
# The property the experiment relies on: at a FIXED batch size, an episode's
# actions do not depend on which other episodes share its batch.
print("size-2 vs size-2 (partner C vs B) max|dA| =",
      float(np.abs(a_same_instr - a_mixed_instr).max()), "  <- must be 0")
print("first actions:", a_alone[0].round(3))
r.close()
