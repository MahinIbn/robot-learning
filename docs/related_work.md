# Related work and novelty check (2026-12-13)

These are working notes. Read each paper in full before writing it up. Starred (*) items were read only in part during the novelty check.

## Closest prior work

| Paper | What it does | What it does not do (our gap) |
|---|---|---|
| **LIBERO-PRO**, Zhou et al., arXiv 2510.03827 (Oct 2025) | Perturbs objects, positions, instructions and environment. Shows trajectories stay "nearly identical" under corrupted instructions. Task-replacement success ≈ 0 on Goal for OpenVLA / π0 / π0.5. 50 episodes per task. | Trajectory similarity is qualitative only (Fig. 1). No record of which task was executed. SmolVLA not evaluated. |
| **LIBERO-Plus**, Fei et al., arXiv 2510.13626 (v3 Dec 2025) | 7 perturbation dimensions. "Models are largely insensitive to language variations." Blank-instruction ablation on OpenVLA-OFT (§4.1). Target replacement drops success to ~0, and the model "still tended to execute the original target action" (§4.2). | Executed behaviour described qualitatively (App. E). Blank-instruction test is inference-time only, with no trained language-blind policy. |
| **LangGap**, Hou & Zhao, arXiv 2603.00592 (Feb 2026) | Same initial scene, new instructions, 99 tasks. Evaluates π0.5, π0, π0-FAST, **SmolVLA**. SmolVLA LIBERO-Goal 44.0% original / 0.0% extended (20 episodes per task). Analytic 1/k ceiling for a language-blind policy. | Success only, no confusion matrix. No timing analysis. No trained blind baseline. 20 episodes per task gives about ±22 pp 95% CIs. |
| **LIBERO-MAX***, Zhang et al. (Pavone), arXiv 2609.36518 (Sep 2026) | Mid-episode world changes after an identical action prefix. 14 policies, including SmolVLA. Bootstrap CIs and McNemar with Holm correction. | Instruction held fixed. **Its statistical protocol is the one we copy.** |

## Statistics and evaluation methodology to cite
- Kress-Gazit et al. 2024, *Robot Learning as an Empirical Science: Best Practices for Policy Evaluation*.
- Snyder et al., RSS 2025, *Is Your Imitation Learning Policy Better than Mine? Policy Comparison with Near-Optimal Stopping* (STEP).
- TRI LBM team 2025, *A Careful Examination of Large Behavior Models for Multitask Dexterous Manipulation*: statistical treatment of policy comparisons.

## Models and assets
- SmolVLA: Shukor et al. 2025. Checkpoint `HuggingFaceVLA/smolvla_libero`. Dataset `HuggingFaceVLA/libero` (LeRobot format).
- LIBERO: Liu et al., NeurIPS 2023 Datasets & Benchmarks.
- LeRobot LIBERO docs: https://huggingface.co/docs/lerobot/libero

## Open discrepancy worth resolving
SmolVLA on LIBERO-Goal: **44.0%** (LangGap's own run, 20 eps/task) vs **~91%** (cited in LIBERO-PRO Table 1 from the SmolVLA paper). A 500-episode reproduction with CIs, plus a check of inference settings (`n_action_steps`, chunk length), settles this directly. That is H1 in the pre-registration.

## Still to read
- [ ] SmolVLA paper: LIBERO protocol details and its reported Goal number
- [ ] LangGap §on SmolVLA evaluation settings
- [ ] Search for "classifier-free guidance VLA language" (2025–26) before trying the optional guidance extension
- [ ] Search for any 2026 work on language-blind baselines on LIBERO
