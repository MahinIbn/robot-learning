"""Single-episode rollout with a decoupled instruction.

Why not ``lerobot-eval``? Its env wrapper (1) always feeds the env's own task
description and (2) auto-resets as soon as the env's *own* BDDL goal is met.
For instruction swaps we need an arbitrary instruction and must keep running
until the *instructed* goal (or the step limit) is reached. So we drive
LIBERO's raw env directly, but reuse LeRobot's exact observation formatting
and processor pipelines so the policy sees the same inputs as in lerobot-eval.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .goals import SUITE, GoalChecker, TaskSpec, load_suite, load_task_specs

MAX_STEPS = 300  # LeRobot's TASK_SUITE_MAX_STEPS["libero_goal"]


@dataclass
class EpisodeResult:
    init_task: int
    init_idx: int
    instruction: str
    instructed_task: int | None  # None for empty / nonsense instructions
    seed: int
    steps: int
    first_hit: list[int | None]  # per task: first step its goal was true, else None
    goals_true_at_t0: list[bool]
    outcome: str  # "instructed" | "task_<k>" | "multiple" | "none"
    wall_time_s: float
    actions: np.ndarray = field(repr=False)

    def record(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "actions"}
        d["success"] = self.outcome == "instructed"
        return d


def classify_outcome(first_hit: list[int | None], instructed: int | None, t0: list[bool]) -> str:
    """Pre-registered outcome rule (PREREGISTRATION.md §5)."""
    if instructed is not None and first_hit[instructed] is not None:
        return "instructed"
    reached = [k for k, h in enumerate(first_hit) if h is not None and not t0[k] and k != instructed]
    if not reached:
        return "none"
    return f"task_{reached[0]}" if len(reached) == 1 else "multiple"


class Runner:
    """Holds a policy and builds envs on demand (one cached env per init task)."""

    def __init__(self, policy_path: str, device: str | None = None, n_action_steps: int | None = None,
                 dtype: str | None = None):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
        from lerobot.envs.factory import make_env_pre_post_processors
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        cfg = PreTrainedConfig.from_pretrained(policy_path)
        cfg.pretrained_path = policy_path
        cfg.device = device
        if n_action_steps is not None:
            cfg.n_action_steps = n_action_steps
        self.policy = get_policy_class(cfg.type).from_pretrained(policy_path, config=cfg)
        self.policy.to(device).eval()
        # SmolVLA ships its weights in bfloat16, which older GPUs (T4) lack fast
        # hardware for. dtype="float32"/"float16" casts every weight; the model
        # code follows the weight dtype. None keeps the checkpoint's own dtypes.
        # "autocast_float16": float32 weights, with PyTorch picking float16 per
        # operation where safe (T4 tensor cores), float32 elsewhere.
        self.dtype = dtype
        self.autocast = None
        if dtype == "autocast_float16":
            self.policy.to(torch.float32)
            self.autocast = torch.float16
        elif dtype is not None:
            self.policy.to(getattr(torch, dtype))
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=cfg,
            pretrained_path=policy_path,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        self.env_pre, self.env_post = make_env_pre_post_processors(
            env_cfg=LiberoEnvConfig(task=SUITE), policy_cfg=cfg
        )
        self.cfg = cfg
        self.device = device
        self.suite = load_suite()
        self.specs: list[TaskSpec] = load_task_specs()
        self._envs: dict[int, tuple] = {}

    def settings(self) -> dict:
        return {
            "policy_type": self.cfg.type,
            "n_action_steps": getattr(self.cfg, "n_action_steps", None),
            "chunk_size": getattr(self.cfg, "chunk_size", None),
            "device": self.device,
            "dtype": self.dtype or "checkpoint (bf16 weights)",
            "max_steps": MAX_STEPS,
        }

    def _env_pool(self, task_id: int, n: int) -> list:
        """n independent envs built from ``task_id``'s BDDL (grown lazily, reused)."""
        from lerobot.envs.libero import LiberoEnv

        if task_id not in self._envs:
            # free envs of other tasks: episodes are ordered by init task
            self.close()
            self._envs[task_id] = []
        pool = self._envs[task_id]
        while len(pool) < n:
            env = LiberoEnv(self.suite, task_id, SUITE, obs_type="pixels_agent_pos", init_states=True)
            pool.append((env, GoalChecker(env._env, self.specs)))
        return pool[:n]

    def _noise(self, gens: list[torch.Generator]) -> torch.Tensor:
        """Per-episode noise: each episode's stream depends only on its own seed,
        never on what else shares the batch. Drawn every step (used or not) so
        the stream position is deterministic."""
        shape = (self.cfg.chunk_size, self.cfg.max_action_dim)
        return torch.stack([torch.randn(shape, generator=g) for g in gens]).to(self.device)

    @torch.inference_mode()
    def _act(self, obs_list: list[dict], instructions: list[str], noise: torch.Tensor) -> np.ndarray:
        from lerobot.envs.utils import preprocess_observation
        from lerobot.utils.constants import ACTION

        batched = _stack_trees(obs_list)
        o = preprocess_observation(batched)
        o["task"] = list(instructions)
        o = self.env_pre(o)
        o = self.preprocessor(o)
        if self.autocast is not None:
            with torch.autocast(device_type=torch.device(self.device).type, dtype=self.autocast):
                a = self.policy.select_action(o, noise=noise)
            a = a.float()
        else:
            a = self.policy.select_action(o, noise=noise)
        a = self.postprocessor(a)
        a = self.env_post({ACTION: a})[ACTION]
        return a.to("cpu").numpy()

    def run_batch(self, episodes: list, max_steps: int = MAX_STEPS,
                  record_frames: bool = False) -> list[tuple[EpisodeResult, list | None]]:
        """Run episodes (all with the same ``init_task``) in lockstep with one
        batched forward pass per step. Finished episodes stop stepping their env
        but stay in the batch, so the policy's action queue keeps a fixed size."""
        init_task = episodes[0].init_task
        assert all(e.init_task == init_task for e in episodes)
        B = len(episodes)
        # Wall-clock breakdown of this batch (seconds), for finding the bottleneck.
        tm = self.timing = dict.fromkeys(
            ["env_build", "reset", "policy", "sim_step", "obs_format", "goal_check"], 0.0)
        tic = time.perf_counter()
        pool = self._env_pool(init_task, B)
        tm["env_build"] = time.perf_counter() - tic
        t_start = time.time()

        tic = time.perf_counter()
        gens, obs_list, t0s = [], [], []
        for ep, (env, checker) in zip(episodes, pool):
            env.init_state_id = ep.init_idx
            obs, _ = env.reset(seed=ep.seed)
            obs_list.append(obs)
            t0s.append(checker.check_all())
            gens.append(torch.Generator().manual_seed(ep.seed))
        self.policy.reset()
        tm["reset"] = time.perf_counter() - tic

        n_tasks = len(self.specs)
        first_hit = [[None] * n_tasks for _ in range(B)]
        actions: list[list[np.ndarray]] = [[] for _ in range(B)]
        frames = [[] for _ in range(B)] if record_frames else None
        steps = [0] * B
        active = [True] * B

        for step in range(1, max_steps + 1):
            tic = time.perf_counter()
            acts = self._act(obs_list, [e.instruction for e in episodes], self._noise(gens))
            tm["policy"] += time.perf_counter() - tic  # includes GPU sync (.cpu() in _act)
            for b, (ep, (env, checker)) in enumerate(zip(episodes, pool)):
                if not active[b]:
                    continue
                actions[b].append(acts[b])
                tic = time.perf_counter()
                raw_obs, _, _, _ = env._env.step(acts[b])  # raw env: no auto-reset (physics + camera render)
                tm["sim_step"] += time.perf_counter() - tic
                tic = time.perf_counter()
                obs_list[b] = env._format_raw_obs(raw_obs)
                tm["obs_format"] += time.perf_counter() - tic
                steps[b] = step
                if frames is not None:
                    frames[b].append(env.render())
                tic = time.perf_counter()
                hits = checker.check_all()
                tm["goal_check"] += time.perf_counter() - tic
                for k, ok in enumerate(hits):
                    if ok and first_hit[b][k] is None and not t0s[b][k]:
                        first_hit[b][k] = step
                if ep.instructed_task is not None:
                    active[b] = first_hit[b][ep.instructed_task] is None
                else:  # empty/nonsense instruction: stop at the first goal reached
                    active[b] = all(h is None for h in first_hit[b])
            if not any(active):
                break
        tm["batch_steps"] = step

        wall = (time.time() - t_start) / B
        out = []
        for b, ep in enumerate(episodes):
            res = EpisodeResult(
                init_task=ep.init_task,
                init_idx=ep.init_idx,
                instruction=ep.instruction,
                instructed_task=ep.instructed_task,
                seed=ep.seed,
                steps=steps[b],
                first_hit=first_hit[b],
                goals_true_at_t0=t0s[b],
                outcome=classify_outcome(first_hit[b], ep.instructed_task, t0s[b]),
                wall_time_s=wall,
                actions=np.stack(actions[b]).astype(np.float32),
            )
            out.append((res, frames[b] if frames is not None else None))
        return out

    def run_stream(self, episodes: list, slots: int, max_steps: int = MAX_STEPS,
                   record_frames: bool = False, on_done=None, limits: dict | None = None) -> list:
        """Continuous batching. ``slots`` lanes step in lockstep with one batched
        forward pass per step; when a lane's episode ends, the next queued episode
        starts in that lane at once, instead of the lane idling until the slowest
        episode of a fixed batch finishes.

        Why every episode's actions are unchanged vs ``run_batch``: the policy
        always sees a batch of exactly ``slots`` (actions depend on batch size),
        and an episode's actions do not depend on what else is in the batch
        (check_pairing.py: size-2 vs size-2 with different partners = 0.0). Each
        episode gets its own noise generator, seeded and drawn exactly as in
        ``run_batch``. Lanes with nothing to run are filled with a copy of a live
        lane's observation and are never stepped. Requires n_action_steps == 1,
        so the policy holds no per-lane state between calls.

        All episodes must share the init task (one env pool) and the instruction
        (instruction length changes language padding). Calls
        ``on_done(episode, result, frames)`` as each episode finishes; returns
        the (episode, result, frames) triples in finishing order.
        ``limits`` ({episode key: max steps}) is for tests: it makes episodes end
        at different times so lane refills can be checked without long rollouts.
        """
        from collections import deque

        assert getattr(self.cfg, "n_action_steps", 1) == 1, "slot refill needs n_action_steps=1"
        init_task, instr = episodes[0].init_task, episodes[0].instruction
        assert all(e.init_task == init_task and e.instruction == instr for e in episodes)
        tm = self.timing = dict.fromkeys(
            ["env_build", "reset", "policy", "sim_step", "obs_format", "goal_check"], 0.0)
        tic = time.perf_counter()
        pool = self._env_pool(init_task, min(slots, len(episodes)))
        tm["env_build"] = time.perf_counter() - tic
        n_tasks = len(self.specs)
        queue = deque(episodes)
        lanes: list[dict | None] = [None] * len(pool)

        def start(i):
            ep = queue.popleft()
            env, checker = pool[i]
            t = time.perf_counter()
            env.init_state_id = ep.init_idx
            obs, _ = env.reset(seed=ep.seed)
            t0 = checker.check_all()
            tm["reset"] += time.perf_counter() - t
            lanes[i] = dict(ep=ep, obs=obs, gen=torch.Generator().manual_seed(ep.seed), t0=t0,
                            first_hit=[None] * n_tasks, actions=[], steps=0, t_start=time.time(),
                            frames=[] if record_frames else None)

        for i in range(len(pool)):
            if queue:
                start(i)
        self.policy.reset()
        filler_gen = torch.Generator().manual_seed(0)
        done_list, calls = [], 0

        while any(lanes):
            live = [i for i, L in enumerate(lanes) if L is not None]
            filler = lanes[live[0]]["obs"]
            obs_list = [lanes[i]["obs"] if i < len(lanes) and lanes[i] else filler for i in range(slots)]
            gens = [lanes[i]["gen"] if i < len(lanes) and lanes[i] else filler_gen for i in range(slots)]
            tic = time.perf_counter()
            acts = self._act(obs_list, [instr] * slots, self._noise(gens))
            tm["policy"] += time.perf_counter() - tic
            calls += 1
            for i in live:
                L, (env, checker) = lanes[i], pool[i]
                ep = L["ep"]
                L["actions"].append(acts[i])
                tic = time.perf_counter()
                raw_obs, _, _, _ = env._env.step(acts[i])  # raw env: no auto-reset
                tm["sim_step"] += time.perf_counter() - tic
                tic = time.perf_counter()
                L["obs"] = env._format_raw_obs(raw_obs)
                tm["obs_format"] += time.perf_counter() - tic
                L["steps"] += 1
                if L["frames"] is not None:
                    L["frames"].append(env.render())
                tic = time.perf_counter()
                hits = checker.check_all()
                tm["goal_check"] += time.perf_counter() - tic
                fh = L["first_hit"]
                for k, ok in enumerate(hits):
                    if ok and fh[k] is None and not L["t0"][k]:
                        fh[k] = L["steps"]
                if ep.instructed_task is not None:
                    finished = fh[ep.instructed_task] is not None
                else:  # empty/nonsense instruction: stop at the first goal reached
                    finished = any(h is not None for h in fh)
                if finished or L["steps"] >= (limits or {}).get(ep.key, max_steps):
                    res = EpisodeResult(
                        init_task=ep.init_task, init_idx=ep.init_idx, instruction=ep.instruction,
                        instructed_task=ep.instructed_task, seed=ep.seed, steps=L["steps"],
                        first_hit=fh, goals_true_at_t0=L["t0"],
                        outcome=classify_outcome(fh, ep.instructed_task, L["t0"]),
                        wall_time_s=time.time() - L["t_start"],  # latency, not cost
                        actions=np.stack(L["actions"]).astype(np.float32),
                    )
                    done_list.append((ep, res, L["frames"]))
                    if on_done is not None:
                        on_done(ep, res, L["frames"])
                    lanes[i] = None
                    if queue:
                        start(i)
        tm["policy_calls"] = calls
        tm["episodes"] = len(episodes)
        return done_list

    def close(self):
        for pool in self._envs.values():
            for env, _ in pool:
                env.close()
        self._envs.clear()


def _stack_trees(trees: list[dict]):
    """Stack per-env observation dicts along a new batch axis (like a gym VectorEnv)."""
    first = trees[0]
    if isinstance(first, dict):
        return {k: _stack_trees([t[k] for t in trees]) for k in first}
    return np.stack([np.asarray(t) for t in trees])
