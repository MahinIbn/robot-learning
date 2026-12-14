"""Run a pre-registered condition. Resumable: already-finished episodes are skipped,
so a Kaggle session that times out can simply be re-run.

Outputs (under --out/<model_tag>/):
  episodes.jsonl        one JSON record per episode
  actions/<key>.npy     the episode's action sequence (for divergence analysis)
  videos/<key>.mp4      optional
  run_settings.json     inference settings, package versions, device

Example:
  python scripts/run_eval.py --condition standard --n-init 5 --tasks 0 1 --video
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import platform
from pathlib import Path

import numpy as np

from vla_audit.conditions import build
from vla_audit.goals import load_task_specs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True,
                    choices=["standard", "swap", "empty", "paraphrase", "noise"])
    ap.add_argument("--policy", default="HuggingFaceVLA/smolvla_libero")
    ap.add_argument("--model-tag", default="smolvla")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--n-init", type=int, default=None, help="override init states per cell")
    ap.add_argument("--tasks", type=int, nargs="*", default=None, help="restrict init tasks")
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=10,
                    help="envs stepped in lockstep with one batched forward pass")
    ap.add_argument("--n-action-steps", type=int, default=None,
                    help="override checkpoint config (deviation: must be logged)")
    ap.add_argument("--dtype", choices=["checkpoint", "float32", "autocast_float16", "bfloat16"],
                    default="checkpoint",
                    help="'checkpoint' keeps the checkpoint's dtypes (bf16): the study setting. "
                         "autocast_float16 halved success in a paired pilot (lab notebook 2026-12-14)")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--paraphrases", default="configs/paraphrases.yaml")
    ap.add_argument("--num-shards", type=int, default=1,
                    help="split the work over N processes (e.g. one per GPU)")
    ap.add_argument("--shard", type=int, default=0, help="which part this process runs")
    ap.add_argument("--device", default=None, help="e.g. cuda:1 (default: cuda if available)")
    args = ap.parse_args()

    out = Path(args.out) / args.model_tag
    (out / "actions").mkdir(parents=True, exist_ok=True)
    sfx = f".shard{args.shard}" if args.num_shards > 1 else ""
    log_path = out / f"episodes{sfx}.jsonl"
    done = set()
    for p in out.glob("episodes*.jsonl"):  # every shard's log: resume skips all finished work
        done |= {json.loads(line)["key"] for line in p.read_text().splitlines() if line.strip()}

    languages = [s.language for s in load_task_specs()]
    eps = build(args.condition, languages, args.paraphrases, args.n_init)
    if args.tasks is not None:
        eps = [e for e in eps if e.init_task in args.tasks]
    # Groups share an init task (one env pool) AND an instruction: instruction length
    # changes language padding. Conditions are generated in this order already.
    groups = []
    for ep in eps:
        if groups and (ep.init_task, ep.instruction) == (groups[-1][0].init_task, groups[-1][0].instruction):
            groups[-1].append(ep)
        else:
            groups.append([ep])
    groups = groups[args.shard::args.num_shards]  # this process's share (whole groups)
    mine = [e for g in groups for e in g]
    pending = [e for e in mine if e.key not in done]
    todo = pending[: args.max_episodes] if args.max_episodes else pending
    todo_keys = {e.key for e in todo}
    groups = [[e for e in g if e.key in todo_keys] for g in groups]
    groups = [g for g in groups if g]
    print(f"{args.condition} shard {args.shard}/{args.num_shards}: {len(mine)} planned, "
          f"{len(mine) - len(pending)} already done, running {len(todo)} in {len(groups)} groups")
    if not todo:
        return  # nothing left: don't spend a minute loading the model

    from vla_audit.rollout import Runner

    runner = Runner(args.policy, device=args.device, n_action_steps=args.n_action_steps,
                    dtype=None if args.dtype == "checkpoint" else args.dtype)
    settings = runner.settings() | {
        "policy": args.policy,
        "lerobot": md.version("lerobot"),
        "torch": md.version("torch"),
        "python": platform.python_version(),
        # renderer changes pixel values slightly -> keep it fixed across a study
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
    }
    try:
        import torch
        if torch.cuda.is_available():
            settings["gpu"] = torch.cuda.get_device_name(runner.device if ":" in runner.device else 0)
    except Exception:
        pass
    settings |= {"batching": "continuous", "slots": args.batch_size,
                 "num_shards": args.num_shards, "shard": args.shard}
    (out / f"run_settings{sfx}.json").write_text(json.dumps(settings, indent=1))
    print(settings)

    # Continuous batching: --batch-size lanes; a finished episode's lane takes the next
    # episode at once. The policy always sees exactly --batch-size inputs (its outputs
    # depend slightly on batch SIZE, never on batch content), so every episode's actions
    # are the same as with fixed batches, and stay paired across conditions.
    n = 0
    with log_path.open("a") as f:
        def on_done(ep, res, frames):
            nonlocal n
            n += 1
            safe = ep.key.replace("|", "_")
            np.save(out / "actions" / f"{safe}.npy", res.actions)
            if frames:
                import imageio.v2 as imageio
                (out / "videos").mkdir(exist_ok=True)
                imageio.mimsave(out / "videos" / f"{safe}.mp4", frames, fps=30)
            rec = res.record() | {"key": ep.key, "condition": ep.condition, "tag": ep.tag,
                                  "slots": args.batch_size}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"[{n}/{len(todo)}] {ep.key} -> {res.outcome} in {res.steps} steps "
                  f"({res.wall_time_s:.0f}s)", flush=True)

        for g in groups:
            runner.run_stream(g, args.batch_size, args.max_steps, args.video, on_done=on_done)
            tm = runner.timing
            print("  group time (s): " + "  ".join(
                f"{k}={v:.0f}" if isinstance(v, float) else f"{k}={v}" for k, v in tm.items()), flush=True)
            with (out / f"timing{sfx}.jsonl").open("a") as tf:
                tf.write(json.dumps(tm | {"init_task": g[0].init_task, "slots": args.batch_size}) + "\n")
    runner.close()


if __name__ == "__main__":
    main()
