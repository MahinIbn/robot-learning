# Does a VLA use the instruction? A counterfactual audit on LIBERO-Goal

LIBERO-Goal's 10 tasks share one kitchen scene, so only the instruction says which task to do. This project gives a vision-language-action policy (SmolVLA) the *wrong* task's instruction from the same initial state, checks all 10 tasks' goal predicates at every step, and asks:

1. How much of the policy's success comes from the instruction, and how much from visual or initial-state cues?
2. When it doesn't follow an instruction, does it carry out *another* task, or fail at the motor level?
3. At which step does the instruction first change the policy's actions?

Hypotheses, conditions, the outcome rule and the analysis plan were fixed before any data was collected: **[PREREGISTRATION.md](PREREGISTRATION.md)**. Positioning against LIBERO-PRO, LIBERO-Plus, LangGap and LIBERO-MAX: [docs/related_work.md](docs/related_work.md).

New to the setup? [docs/how_it_works.md](docs/how_it_works.md) explains every concept and design decision. [docs/kaggle_guide.md](docs/kaggle_guide.md) walks through running the experiments on free Kaggle GPUs.

## Status

- [x] Pre-registration
- [x] Cross-task goal checker (all 10 goals evaluated in any task's scene; none true at reset)
- [x] Batched rollout with decoupled instruction and per-episode seeded noise (exact pairing across conditions)
- [x] Statistics: Wilson/Clopper–Pearson, power/MDD, exact McNemar, bias-corrected MI, cluster bootstrap, divergence time with noise floor, Cohen's κ
- [ ] Paraphrases hand-verified (`configs/paraphrases.yaml`)
- [ ] Kaggle pilot: cost per episode and first success rate
- [ ] C1 standard (H1 reproduction) → C5 noise floor → C2 swap → C3 empty → C4 paraphrase
- [ ] Language-blind baseline (M0)
- [ ] Analysis, failure taxonomy, write-up

## Layout

```
PREREGISTRATION.md        hypotheses + analysis plan (dated; deviations logged at the bottom)
src/vla_audit/
  goals.py                parse every task's BDDL goal, evaluate all of them in a live env
  rollout.py              batched lockstep rollout; instruction decoupled from env task
  conditions.py           episode lists for C1–C5, paired seeds
  stats.py                all statistics (pure numpy/scipy, unit-tested)
scripts/
  run_eval.py             run a condition (resumable, logs JSONL + per-episode actions)
  check_pairing.py        determinism check: actions independent of batch composition
  inspect_suite.py        print tasks/goals; check that no goal is true at reset
  setup_wsl.sh            local CPU env (debugging only; ~16 s/step on CPU)
  setup_kaggle.sh         GPU env on Kaggle/Colab
notebooks/kaggle_eval.ipynb
configs/paraphrases.yaml  C4 instructions (must be hand-verified before use)
tests/                    pytest (stats + outcome rule + condition sizes/pairing)
```

## Reproduce

```bash
bash scripts/setup_wsl.sh                         # or scripts/setup_kaggle.sh on a GPU box
export MUJOCO_GL=egl                              # osmesa on CPU-only machines
python -m pytest -q
python scripts/run_eval.py --condition standard   # 500 episodes; re-run to resume
```

Each output directory contains `run_settings.json`, which records package versions, the device, and the checkpoint's inference settings (`n_action_steps`, `chunk_size`).

## Notes on fidelity to `lerobot-eval`

The rollout reuses LeRobot's own `LiberoEnv` observation formatting, `preprocess_observation`, the LIBERO env processor and the policy's pre/post-processors. It departs from `lerobot-eval` in two deliberate ways:
- It steps LIBERO's raw env, because the wrapper auto-resets when the env's *own* goal is met, which would cut swap episodes short.
- It passes explicit per-episode noise, so results don't depend on batch composition.

H1 checks that standard-condition success matches the reference.
