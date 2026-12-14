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
    args = ap.parse_args()

    out = Path(args.out) / args.model_tag
    (out / "actions").mkdir(parents=True, exist_ok=True)
    log_path = out / "episodes.jsonl"
    done = set()
    if log_path.exists():
        done = {json.loads(line)["key"] for line in log_path.read_text().splitlines() if line.strip()}

    languages = [s.language for s in load_task_specs()]
    eps = build(args.condition, languages, args.paraphrases, args.n_init)
    if args.tasks is not None:
        eps = [e for e in eps if e.init_task in args.tasks]
    pending = [e for e in eps if e.key not in done]
    todo = pending[: args.max_episodes] if args.max_episodes else pending
    print(f"{args.condition}: {len(eps)} planned, {len(eps) - len(pending)} already done, "
          f"running {len(todo)}")

    from vla_audit.rollout import Runner

    runner = Runner(args.policy, n_action_steps=args.n_action_steps,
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
            settings["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    (out / "run_settings.json").write_text(json.dumps(settings, indent=1))
    print(settings)

    # Batches share an init task (one env pool) AND an instruction: mixing instructions
    # changes language padding and perturbs every episode's actions (see check_pairing.py).
    # Conditions are generated in this order already, so batches stay full.
    batches, cur = [], []
    for ep in todo:
        if cur and (ep.init_task != cur[0].init_task or ep.instruction != cur[0].instruction
                    or len(cur) == args.batch_size):
            batches.append(cur)
            cur = []
        cur.append(ep)
    if cur:
        batches.append(cur)

    n = 0
    with log_path.open("a") as f:
        for batch in batches:
            # Policy outputs depend (slightly) on batch SIZE through low-precision kernels,
            # so pad every batch to exactly --batch-size with throwaway copies; their
            # results are discarded. This keeps episodes paired across conditions.
            padded = batch + [batch[-1]] * (args.batch_size - len(batch))
            results = runner.run_batch(padded, args.max_steps, args.video)[: len(batch)]
            for ep, (res, frames) in zip(batch, results):
                n += 1
                safe = ep.key.replace("|", "_")
                np.save(out / "actions" / f"{safe}.npy", res.actions)
                if frames:
                    import imageio.v2 as imageio
                    (out / "videos").mkdir(exist_ok=True)
                    imageio.mimsave(out / "videos" / f"{safe}.mp4", frames, fps=30)
                rec = res.record() | {"key": ep.key, "condition": ep.condition, "tag": ep.tag,
                                      "batch_size": len(batch)}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"[{n}/{len(todo)}] {ep.key} -> {res.outcome} in {res.steps} steps "
                      f"({res.wall_time_s:.1f}s/ep amortized)")
            tm = runner.timing
            print("  batch time (s): " + "  ".join(f"{k}={v:.0f}" if k != "batch_steps" else f"{k}={v}"
                                                  for k, v in tm.items()), flush=True)
            with (out / "timing.jsonl").open("a") as tf:
                tf.write(json.dumps(tm | {"init_task": batch[0].init_task, "batch_size": len(padded)}) + "\n")
    runner.close()


if __name__ == "__main__":
    main()
