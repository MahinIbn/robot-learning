# Lab notebook

Dated, append-only. Record what was run, what was seen and what was decided, including dead ends.

## 2026-12-13

**Novelty check.** LIBERO-PRO, LIBERO-Plus, LangGap and LIBERO-MAX together cover same-scene instruction changes and blank instructions, but report success only. None records *which* task was executed instead, times action divergence, trains a language-blind baseline, or analyses statistical power. These four became the study's contribution. Notes: `related_work.md`.

**Environment.** LeRobot 0.4.4, torch 2.10 (CPU), Python 3.10, WSL2 Ubuntu 22.04. `lerobot[libero]` needs `linux-libc-dev` and `python3.10-dev` to build `evdev` (a teleoperation dependency we don't use).

**Goal checker.** All 10 LIBERO-Goal BDDL goals resolve against every task's scene (same object names). No goal is true after reset for init states 0–2 of any task. Note: task 3 "open the top drawer and put the bowl inside" checks only `(in bowl top_region)`, not the drawer being open.

**Checkpoint config.** `HuggingFaceVLA/smolvla_libero` has `n_action_steps=1`, `chunk_size=50`, 10 flow steps, language padded to the longest instruction in the batch (max 48 tokens). It replans every control step, so a 300-step episode is 300 forward passes. *Possible source of the 44% (LangGap) vs ~91% gap if evaluations differed on this setting. Check in H1.*

**CPU cost.** 15.8 s per control step, batch 1, 12-core CPU. A full episode would take about 80 minutes. CPU is for debugging only.

**Wrapper behaviour.** LeRobot's `LiberoEnv.step` auto-resets when the env's *own* BDDL goal succeeds. In a swap episode, the run would silently reset if the policy completed the init-source task. The rollout therefore steps the raw LIBERO env.

**Determinism.**
- Same episode, same batch size: bit-identical actions (max |Δ| = 0.0).
- Same episode at batch size 1 vs 2: max |Δa| = 0.0187 over 3 steps, the **same value whether the partner had the same or a different instruction**. So the dependence is on batch *size*, not batch content. Likely cause: low-precision kernels in the VLM backbone choosing different reduction orders by batch size.
- Fix: pad every batch to a fixed size with throwaway copies, and keep batches homogeneous in instruction.
- Verified: at batch size 2, episode A's actions are bit-identical with partner C (same instruction) or partner B (different instruction): max |Δ| = 0.0. Caveat: B's and A's instructions probably tokenize to the same length, so padding effects weren't really tested. Instruction-homogeneous batching stays as a safeguard.
- **Implication beyond this project:** `lerobot-eval` success rates may depend on `--eval.batch_size`. Worth one controlled measurement (same 50 episodes at batch 1 vs 10) as a side result.

## 2026-12-13 — Kaggle bring-up
- Kaggle installed lerobot 0.7.x by default, and 0.7 renamed the `LiberoEnv` config class. Pinned `lerobot==0.4.4`, the tested version.
- Building a LIBERO env with `MUJOCO_GL=egl` segfaults on Kaggle (exit 139): the container has CUDA but no NVIDIA EGL driver. Added `scripts/pick_renderer.py`, which tries egl, then osmesa, each in a subprocess. Locally (WSL, no GPU): egl fails, osmesa works and renders two 256×256 camera images. The renderer is now logged in `run_settings.json`.
- Not a pre-registration deviation (no data collected yet), but all study runs must use the same renderer.
- Update: on Kaggle, env construction segfaults with **both** egl and osmesa (exit -11), so the renderer was not the cause. The main difference from the working local setup is Python 3.13 (Kaggle) vs 3.10 (local). Fix: `setup_kaggle.sh` now builds an isolated Python 3.10 venv (`/root/lerobot-venv`) with torch 2.10+cu126 and lerobot 0.4.4. Dependency resolution checked offline: mujoco 3.3.7, robosuite 1.4.0, numpy 2.2.6, the same as local. Renderer test now runs with `-X faulthandler` so a future segfault shows where it happened.
- On the 3.10 venv, the EGL test **hung for over an hour** instead of crashing. The 10-min `subprocess.run` timeout never fired, probably because the process was stuck inside the driver. Changes: the renderer test now uses its own process group, writes output to a file rather than a pipe, and has a 5-min hard kill; it is osmesa-only by default (`--try-egl` is opt-in). Each env gets its own `LIBERO_CONFIG_PATH`. Consequence: rendering runs on the CPU on Kaggle, and the pilot will show what that costs in speed.
- **Determinism check on Kaggle (T4, osmesa, 20 steps):** repeat run max|Δa| = 0.0; batch 1 vs 2 = 0.0511, identical for same- and mixed-instruction partners; size-2 vs size-2 (partner C vs B) = **0.0**. Same pattern as locally: actions depend on batch *size* only, never on batch *content*. Fixed-size padding is confirmed on the study hardware.

## 2026-12-14 — Pilot (standard, 5 init states × 10 tasks, T4 + osmesa)
- **Success 42/50 = 84%** (Wilson 95% CI 71.5–91.7%). Per task: t0 4/5, t1 4/5, t2 5/5, t3 4/5, t4 5/5, t5 4/5, t6 4/5, t7 5/5, t8 5/5, t9 2/5. Consistent with the ~90% reported for this checkpoint. **H1 is answered: the harness (n_action_steps=1, our env loop) reproduces the expected performance**, so the 44% reported by LangGap reflects their setup, not the model. All 8 failures were "none" (300-step timeouts). No episode reached a wrong goal.
- Successful episodes took 61–200 steps. Task 9 is the hardest (3 timeouts).
- **Cost problem:** the pilot took 3.1 h. Batch time ≈ 210 s fixed + ~4.1 s per batch-step (10 envs). Projected full study: about 112 s per episode × 2550 ≈ **79 GPU-hours** (my estimate was 15–20 h). Local timing on a 2-env batch: env build ~11 s per env, reset ~4.5 s per env, sim step ~0.15 s per env-step. Added a per-batch timing breakdown (`timing.jsonl`) to find the Kaggle bottleneck before optimizing.
- **Kaggle timing (1 batch of 10, 40 steps):** env_build 40 s, reset 52 s, **policy 140 s (3.5 s/step)**, sim_step 108 s (2.7 s/step for 10 envs), obs_format and goal_check ≈ 0. The policy is the largest cost.
- Cause candidate: SmolVLA's weights are **bfloat16** (VLM 507M, expert 93M); the T4 (Turing) has no bf16 tensor cores. Added `--dtype {float32, autocast_float16}` and `scripts/bench_policy.py`. Local CPU, batch 2: bf16 30.7 s/step, **float32 6.6 s/step (4.7× faster)**. Actions vs bf16: mean |Δ| 0.034, max 0.108. **Yardstick:** changing only the noise seed (bf16) gives mean |Δ| 0.055, max 0.298. So the float32 change is smaller than ordinary sampling variation. A plain float16 cast fails (inputs remain float32), so autocast is the float16 variant (GPU only). Any dtype change needs a re-pilot before use and must be logged as a pre-data deviation.
- **Kaggle T4 benchmark (batch 10, median of 5):** bf16 **3.09 s/step**; float32 2.17 s/step (mean |Δa| 0.039, max 0.208); **autocast_float16 1.08 s/step** (mean 0.039, max 0.208; finite). Yardstick, noise seed only: mean 0.063, max 0.446. autocast-fp16 ≈ float32 numerically and is 2.9× faster than bf16. **Decision:** adopt `autocast_float16`, provisionally (deviation logged), pending a paired re-pilot on the same 50 episodes. The bf16 pilot's per-episode outcomes are recorded above for the McNemar comparison: failures at (task, init) = (0,0), (1,1), (3,2), (5,1), (6,3), (9,0), (9,1), (9,2).
- New projected step cost: policy ~1.1 s + sim ~2.7 s, so the **simulator now dominates**. The next lever is stepping the 10 envs in parallel worker processes (depends on the CPU count; cell 1 now prints `nproc`).

## 2026-12-14 — Paired re-pilot with autocast_float16: REJECTED
- Determinism under autocast-fp16 holds (size-2 vs size-2 = 0.0; batch 1 vs 2 = 0.040).
- **Success 24/50 = 48%** (Wilson 35–61%) vs bf16 42/50 = 84% on the *same* episodes and seeds. 18 episodes succeeded only in bf16, 0 only in fp16; exact McNemar p = 7.6e-6. Per task: t3 0/5, t5 0/5, t9 0/5, t6 1/5 (bf16: 4, 4, 2, 4). One wrong-goal outcome appeared (t3 init 3 → task_4).
- **Lesson (worth a sentence in the write-up):** I compared the *size* of a systematic numeric bias (mean |Δa| 0.039) with the *size* of sampling noise (0.063) and concluded it was harmless. That comparison is invalid. Seed noise is a fresh draw from the policy's own action distribution, so it averages out. A precision change shifts every step in a correlated way, and in closed loop those shifts compound over ~100–300 steps into different states. Per-step action agreement does not predict closed-loop success. Likely mechanism: the action expert was trained on bf16-rounded VLM features, so higher-precision features are a small distribution shift. (float32 had the same per-step Δ, so it is probably affected too; untested.)
- Decision: revert to bf16 (deviation reverted in PREREGISTRATION.md). Speed must come from numerics-preserving changes only.
- Kaggle has `nproc` = 4. Speed levers that leave every episode's actions bit-identical: (1) **continuous batching**: refill a slot as soon as its episode ends, instead of waiting for the slowest of 10 (actions depend on batch size, not content, so this changes nothing per episode); (2) **both T4s**: two processes, each on its own GPU, each taking half the episode groups.
- Built both. `run_stream` (continuous batching) plus `scripts/check_stream.py`: 3 episodes with step limits 2/4/3 through 2 lanes (refill mid-run, then a filler lane) vs `run_batch` references. **max |Δa| = 0.0 for all three**; 5 policy calls as expected. `scripts/run_shards.py` locally with 2 CPU shards: work split by group, separate logs, and a resume run executed 0 episodes. The Kaggle pilot re-run must reproduce all 50 bf16-pilot episodes exactly (outcome and step count); the summary cell checks this.

## 2026-12-14 — Pilot re-run: continuous batching + 2 T4 shards
- Determinism check reproduced the first run digit for digit (batch 1 vs 2 = 0.0511249303817749; size-2 vs size-2 = 0.0; same first actions).
- **50/50 episodes identical to the bf16 pilot in outcome and step count**; success 42/50. The new execution path is behaviour-preserving on the study hardware.
- Wall time 1.7 h (shards: 1.2 h and 1.7 h) vs 3.1 h. Policy ≈ 3.45 s per call (batch 10); sim ≈ 0.3 s per env-step; reset ≈ 6.5 s per episode; env build ≈ 22 s per scene. Refill was not exercised (5 episodes per group < 10 slots).
- Projection: standard condition (50 episodes per group, mean ~140 steps) ≈ 1.5 h per group per process → ~7–8 h wall on 2 GPUs. Swap/paraphrase groups have only 10 episodes, so they gain little from refill → whole study ≈ 50 h. Next lever to test: whether mixing instructions of different token lengths in one batch leaves actions bit-identical. If so, groups can be per scene only.

## 2026-12-15 — Instruction mixing within a batch: NOT bit-identical
- Token lengths (instruction + "\n"): t1 7, t2 10, t3 10, t4 9, t5 10, t6 8, t7 5, t8 7, t9 8 (t0 cut off in the log).
- `check_mixing.py` (CPU, 3 steps, scene 2): episode A (shortest instruction, task 7) with a same-instruction partner vs the longest-instruction partner (task 2): **max |Δa| = 0.027**. Padding to a longer length changes the matrix shapes and therefore rounding. So **groups stay per (scene, instruction)**.
- This explains why `check_pairing.py` showed 0.0 for a "mixed" partner: tasks 1 and 8 both have 7 tokens. The caveat recorded on 2026-12-13 was correct, and instruction-homogeneous batching was a necessary safeguard, not just a precaution.
- Possible later optimisation: mixing instructions of *equal* token length may be bit-identical (the t1/t8 case). It needs a per-pair check before use.

## 2026-12-15 — C1 standard (500 episodes): H1 NOT met
- **382/500 = 76.4% (Wilson 95% CI 72.5–79.9%)**. Pre-registered band 86–96% (or 87–97% with the corrected 92% reference): **outside**. Per the pre-registration, other conditions wait until the cause is investigated.
- Per task: t0 72%, t1 82%, t2 88%, **t3 42%**, t4 92%, t5 76%, t6 72%, t7 100%, t8 90%, **t9 50%**. All 118 failures are `none` (timeouts); no wrong-goal outcomes; no goal true at t0.
- The run reproduced the pilot's 50 episodes exactly (step counts 50/50), so the pipeline is deterministic across sessions. Init states 5–49 alone: 75.6%. The pilot's 84% was a favourable subset.
- **Not a time-limit artefact:** only 0.5% of successes finish after step 250, and 2.1% after 200. Task 3's latest success is at step 246.
- Compute: 17.5 process-hours (policy 9.1 h, sim 7.3 h, reset 0.9 h), so about 8.8 h wall on 2 GPUs.
- **What the reference really is:** the paper reports 92% (0.45B), 91% (2.25B), 88% (0.24B), each over 10 trials per task (95% CI for 92/100 ≈ 85–96%). The paper's own LIBERO ablations range from 85% to 94% on Goal. The paper trained on `physical-intelligence/libero`, and nothing ties the Hub checkpoint to Table 2. The model card has no LIBERO success numbers. It does list a third-party evaluation ("provael", LIBERO-Goal Substitution, unsafe 7/50), which **must be reviewed for overlap with C2**.
- Code review vs LeRobot's own path: image size (256, same as `lerobot-eval`, because the 360 in `LiberoEnv` config is never passed through `gym_kwargs`), init-state selection, 10 settle steps, raw stepping, processors: all identical.
- **Next diagnostic:** `lerobot-eval` (LeRobot's own loop) on the same Kaggle setup, init states 0–9 per task. Our harness on those 100 episodes: 76/100 (per task 4, 8, 8, 5, 10, 9, 7, 10, 10, 5). About 76 means the harness is faithful and the gap lies in checkpoint / T4 bf16 numerics / osmesa rendering. About 90 means a harness bug.
