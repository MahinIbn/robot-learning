"""Evaluate every LIBERO-Goal task's goal predicates in an arbitrary simulator state.

LIBERO's own ``check_success`` only checks the goal of the BDDL file the env
was built from. All LIBERO-Goal tasks share one scene and the same object
names, so we parse each task's BDDL goal and evaluate it against the live
env's ``object_states_dict``. This lets us record *which* task the policy
accomplished, not just whether it accomplished the instructed one.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

SUITE = "libero_goal"


@dataclass(frozen=True)
class TaskSpec:
    task_id: int
    name: str
    language: str
    bddl_path: str
    goal_state: tuple[tuple[str, ...], ...]  # e.g. (("on", "akita_black_bowl_1", "flat_stove_1_cook_region"),)


def load_suite(suite_name: str = SUITE):
    from libero.libero import benchmark

    return benchmark.get_benchmark_dict()[suite_name]()


def load_task_specs(suite_name: str = SUITE) -> list[TaskSpec]:
    from libero.libero import get_libero_path
    from libero.libero.envs.bddl_utils import robosuite_parse_problem

    suite = load_suite(suite_name)
    specs = []
    for tid in range(suite.n_tasks):
        task = suite.get_task(tid)
        path = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        parsed = robosuite_parse_problem(path)
        goal = tuple(tuple(str(x) for x in pred) for pred in parsed["goal_state"])
        specs.append(TaskSpec(tid, task.name, task.language, path, goal))
    return specs


class GoalChecker:
    """Evaluates all tasks' goals against one live LIBERO env.

    ``raw_env`` is LIBERO's ``OffScreenRenderEnv`` (``LiberoEnv._env`` in LeRobot).
    """

    def __init__(self, raw_env, specs: list[TaskSpec]):
        self.domain = raw_env.env  # the BDDL problem domain holding object_states_dict
        self.specs = specs
        missing = {
            name
            for s in specs
            for pred in s.goal_state
            for name in pred[1:]
            if name not in self.domain.object_states_dict
        }
        if missing:
            raise KeyError(
                f"Goal predicates reference objects absent from this scene: {sorted(missing)}. "
                "Cross-task goal evaluation assumes all tasks share one scene."
            )

    def _eval(self, pred: tuple[str, ...]) -> bool:
        return bool(self.domain._eval_predicate(list(pred)))

    def check_all(self) -> list[bool]:
        """One bool per task: is that task's (conjunctive) goal satisfied now?"""
        return [all(self._eval(p) for p in s.goal_state) for s in self.specs]
