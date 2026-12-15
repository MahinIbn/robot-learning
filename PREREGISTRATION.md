# Pre-registration: Does a VLA use the instruction? A counterfactual audit on LIBERO-Goal

**Registered:** 2026-12-13, before any policy rollouts were run.
**Status:** v1. Any later change goes in the *Deviations* log at the bottom, with a date and reason. Earlier text is never edited silently.

---

## 1. Question

LIBERO-Goal's 10 tasks share one kitchen scene, so the instruction is the only reliable signal for which task to do. We ask:

1. **Attribution.** How much of a VLA's LIBERO-Goal success comes from following the instruction, and how much from visual or initial-state cues?
2. **Substitution.** When the policy fails to follow an instruction, does it carry out *another task's* goal (misgrounding), or does it fail at the motor level (no goal reached)?
3. **Timing.** At which step of an episode does the instruction first change the policy's actions, and does that depend on which objects the two tasks share?

## 2. Positioning (what is already known)

- **LIBERO-PRO** (2510.03827) and **LIBERO-Plus** (2510.13626) report that VLAs ignore corrupted or blank instructions and fail on replaced targets. They report success rates only; which behaviour was executed instead is shown qualitatively.
- **LangGap** (2603.00592) creates *new* instructions in the same scenes. It reports SmolVLA at 44.0% on standard LIBERO-Goal from 20 episodes per task, against roughly 90% reported elsewhere. It gives an analytic 1/k ceiling for a language-blind policy but does not train one.
- **LIBERO-MAX** (2609.36518) studies mid-episode world changes with the instruction held fixed.

**This study adds:** (a) an instruction→achieved-goal **confusion matrix** in which every episode is scored against all 10 goal predicates; (b) a **measured language-driven action-divergence time**, with a noise floor calibrated from sampling noise; (c) a **trained language-blind baseline** in the same scene; (d) an **initial-state leakage** test; (e) a **power analysis** of LIBERO evaluation sizes.

## 3. Models

| ID | Model | Checkpoint | Role |
|---|---|---|---|
| M1 | SmolVLA (~450M) | `HuggingFaceVLA/smolvla_libero` | Primary |
| M0 | Language-blind policy (Diffusion Policy or ACT, LeRobot) | trained here on `HuggingFaceVLA/libero`, LIBERO-Goal episodes only, with no language input | Control |
| M2 | π0 / π0.5 (openpi or LeRobot port) or OpenVLA-OFT | public LIBERO checkpoint | Stretch goal, only if it runs on a free 16 GB T4 |

Inference settings (action-chunk length, `n_action_steps`, image resolution) follow the checkpoint's own config. They are recorded per run and never tuned on any test condition.

## 4. Conditions

Notation: *s* is the task whose BDDL file and init states build the environment ("init source"); *i* is the instruction given to the policy.

| ID | Condition | Design | Episodes / model |
|---|---|---|---|
| C1 | Standard | i = s, 50 init states × 10 tasks | 500 |
| C2 | Instruction swap | i ≠ s, all 90 ordered pairs × 10 init states (the first 10 of each task's 50) | 900 |
| C3 | Empty instruction | i = "", 50 × 10 | 500 |
| C4 | Paraphrase | 5 paraphrases per task (2 lexical, 2 structural, 1 underspecified), 10 init states each | 500 |
| C5 | Same-instruction noise floor | C1 instruction, init states 0–4, 3 policy noise seeds | 150 |

M0 runs C1 only, since its input has no instruction. Paraphrases are drafted by an LLM, then checked by hand against the BDDL goal *before* any C4 run. The frozen list is `configs/paraphrases.yaml`.

**Seeding.** Episode (s, init_idx) uses a policy-noise seed derived deterministically from (s, init_idx), shared across conditions. Paired comparisons are therefore exactly paired: same physics start, same sampling noise, different instruction.

## 5. Outcome definition (fixed before data)

At every control step we evaluate all 10 LIBERO-Goal goal predicates in the current simulator state. Goals already true at t=0 are logged and excluded for that episode.

- The episode ends when the **instructed** goal becomes true, or at the step limit. The limit is the same as LeRobot's LIBERO-Goal default and is recorded.
- **Outcome label:** `instructed` if the instructed goal was reached. Otherwise the single other goal that became true at any step, or `multiple` if more than one did, or `none` if none did. For C3 (no instruction goal), the label is whichever goal was reached, or `none` / `multiple`.

## 6. Hypotheses (directional, falsifiable)

- **H1 (reproduction).** C1 success for M1 falls within ±5 pp of the checkpoint's reported LIBERO-Goal number. *No direction predicted.* If it doesn't, we find the cause (preprocessing, `n_action_steps`, rendering backend) before any other condition runs, and record it.
- **H2 (attribution).** M1's normalized MI(instruction; outcome) on C1∪C2 is greater than M0's, and greater than M1's own under C3, with cluster-bootstrap 95% CIs that do not overlap.
- **H3 (substitution structure).** Of M1's C2 failures, more than half are `wrong task` rather than `none`. Wrong-task outcomes concentrate in pairs that share the manipulated object (the bowl tasks), more than a uniform-over-pairs null predicts (permutation test).
- **H4 (timing).** Language-driven divergence time is shorter for pairs with different first-manipulated objects than for pairs that share one (one-sided Mann–Whitney U).
- **H5 (init-state leakage).** Under C3, P(reach goal s | init from s) does not exceed P(reach goal s | init from s′≠s) by more than 5 pp. A violation means init states leak task identity, which would weaken LIBERO-Goal as a language test.
- **H6 (paraphrase).** Structural paraphrases cause a larger paired success drop than lexical ones (McNemar on each, Holm-corrected).

## 7. Analysis plan

- **Proportions:** Wilson 95% CIs; Clopper–Pearson reported as a check.
- **Paired comparisons** (C1 vs C4, matched init state and seed): exact McNemar, Holm correction within each family.
- **MI:** Miller–Madow-corrected plug-in estimate. 95% CIs from 2,000 cluster-bootstrap resamples, resampling init states.
- **Divergence:** threshold τ = 99th percentile of per-step action distance in C5 (same instruction, different noise seed). Divergence time = first step with distance > τ. Pairs that never diverge are reported separately, not dropped.
- **Power:** for each reported comparison, give the minimum detectable difference at the achieved n. Separately, take published LIBERO-Goal gains between methods and report how many fall below the MDD at their stated evaluation size.
- **Failure taxonomy.** Hand-code a stratified sample of 100 failure videos as `wrong-task`, `right-object-wrong-goal`, `grasp-failure`, `drop/collision`, or `stall/timeout`. Recode a blind random 20% at least 7 days later and report Cohen's κ.

## 8. Exclusions

Only simulator crashes or rendering errors are excluded, and their count is reported. No episodes are excluded for any other reason.

## 9. Compute budget

Free tiers only: Kaggle (30 GPU-hours per week, T4/P100) for M1/M2 runs, a local WSL2 CPU for smoke tests. Before scaling, one timed 50-episode run sets the cost per episode. If the budget is short, C2 drops to 5 init states per pair first, and that cut is logged.

---

## Deviations log

| Date | Change | Reason |
|---|---|---|
| 2026-12-14 | Policy inference runs with float32 weights under `torch.autocast(float16)` (`--dtype autocast_float16`) instead of the checkpoint's bfloat16 weights. **Provisional** until a paired re-pilot (same 50 episodes and seeds as the bf16 pilot) shows no material change in success. | Made before any study data was collected (only the 50-episode pilot existed). The T4 has no bfloat16 hardware: bf16 took 3.09 s/step (batch 10), autocast-fp16 1.08 s/step. Actions vs bf16: mean \|Δ\| 0.039, below the change from re-drawing the noise seed alone (0.063). Without the change the study would need ~79 GPU-hours. |
| 2026-12-14 | **Reverted** the row above: the study uses the checkpoint's bfloat16 weights, as originally registered. | Paired re-pilot (same 50 episodes and seeds): bf16 42/50, autocast-fp16 24/50. 18 episodes succeeded only under bf16 and 0 only under fp16 (exact McNemar p = 7.6e-6). The per-step action difference was not a valid proxy for closed-loop success. |
| 2026-12-15 | H1 reference value clarified: **92%** (SmolVLA paper, arXiv 2506.01844, Table 2, 0.45B model, 10 trials per task), not "~91%". Band becomes 87–97%. Recorded *after* seeing C1 (76.4%); the verdict is the same under either value. | The ~91% came second-hand from LIBERO-PRO and matches the paper's 2.25B row. M1 is the 0.45B model. Note: nothing links the released checkpoint `HuggingFaceVLA/smolvla_libero` to the paper's Table 2 run (the paper trained on `physical-intelligence/libero`). |
