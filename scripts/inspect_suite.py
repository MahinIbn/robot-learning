"""Print LIBERO-Goal tasks, their goal predicates, and sanity-check cross-task goal
evaluation: no goal should be true in any task's initial states."""

import json
import sys

import numpy as np

from lerobot.envs.libero import LiberoEnv
from vla_audit.goals import GoalChecker, load_suite, load_task_specs

specs = load_task_specs()
for s in specs:
    print(f"[{s.task_id}] {s.language!r}\n     goal={s.goal_state}")

n_init = int(sys.argv[1]) if len(sys.argv) > 1 else 3
suite = load_suite()
t0_true = np.zeros((len(specs), len(specs)), dtype=int)
for s in specs:
    env = LiberoEnv(suite, s.task_id, "libero_goal", obs_type="pixels_agent_pos", init_states=True)
    checker = GoalChecker(env._env, specs)
    for i in range(n_init):
        env.init_state_id = i
        env.reset(seed=0)
        t0_true[s.task_id] += np.array(checker.check_all(), dtype=int)
    env.close()
print(f"\nGoals already true after reset (rows=init source, cols=goal), over {n_init} init states:")
print(t0_true)
json.dump([s.__dict__ for s in specs], open("outputs/task_specs.json", "w"), indent=1, default=list)
