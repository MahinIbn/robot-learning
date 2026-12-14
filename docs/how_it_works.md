# How this project works, and why each decision was made

Written for someone with a CS background who is new to robotics. Read it once end to end. You should be able to defend every line in an interview.

---

## Part 1: The concepts

**Robot policy.** A function from *what the robot sees* to *what it does next*. Ours takes two camera images (a fixed "agent view" camera and a wrist camera), the gripper's position and orientation, and a text instruction. It outputs an **action**: a 7-number vector. Three numbers move the gripper in x/y/z, three rotate it, and the last opens or closes it. The policy is called again at every **control step**, and the simulator advances a fraction of a second per step.

**VLA (vision-language-action model).** A policy built on a pretrained vision-language model, the kind of model that can caption images, with an extra "action head" fine-tuned on robot demonstrations. The idea is that web-scale language and vision knowledge carries over to robot control. **SmolVLA** is a small open VLA (~450M parameters) from Hugging Face. We use a checkpoint fine-tuned on LIBERO.

**Action chunk.** SmolVLA predicts the next 50 actions at once (`chunk_size=50`). A setting called `n_action_steps` controls how many of those are actually executed before asking the model again. In this checkpoint it is 1: it predicts 50, executes 1, then predicts again. That's accurate but expensive, and it is why the CPU is so slow (300 forward passes per episode).

**Flow matching and noise.** SmolVLA's action head *generates* actions. It starts from random noise and refines it in 10 steps into an action chunk, much like image diffusion models. So the policy is **stochastic**: different noise gives slightly different actions. This matters for how we design comparisons (Part 2, decision 6).

**Simulator.** **MuJoCo** is the physics engine. **robosuite** builds robot arms and tasks on top of it. **LIBERO** is a benchmark built on robosuite: 130 kitchen and household manipulation tasks in suites. **LeRobot** is Hugging Face's library that wraps all of this, plus the policies.

**LIBERO-Goal.** One suite of 10 tasks that all use **the same kitchen scene**: a stove, a cabinet with drawers, a bowl, a plate, a wine bottle and rack, cream cheese. Since the scene is the same, the robot can only know which task to do from the **instruction**. That makes it the natural place to test whether a VLA actually reads language. In other suites, the scene layout alone often gives the task away.

**BDDL.** The task-definition language LIBERO uses. Each task's file lists the objects, the initial arrangement, and a **goal**: a logical condition such as `(on akita_black_bowl_1 flat_stove_1_cook_region)`, meaning the bowl is on the stove. The simulator checks it with geometry (contacts and positions).

**Init states.** Each task ships 50 fixed starting configurations, with objects slightly shifted. Everyone evaluates on the same 50, so "500 episodes" in LIBERO means 10 tasks × 50 init states.

**Episode and success rate.** An **episode** is one attempt: reset to an init state, then run the policy until the goal is met or 300 steps pass. The **success rate** is the fraction of episodes that met the goal. It is the main number every robot-learning paper reports.

**Headless rendering (EGL / OSMesa).** The policy needs camera images, so the simulator must render even on a server with no monitor. **EGL** renders on the GPU (fast). **OSMesa** renders on the CPU (slower, works almost everywhere). Kaggle's container turned out to lack NVIDIA's EGL driver, so building an env there segfaulted (exit code 139). `scripts/pick_renderer.py` now tests both in throwaway subprocesses, and the notebook uses the first one that works. The renderer is recorded in `run_settings.json` because it can shift pixel values slightly, so one study should use one renderer throughout. The policy itself still runs on the GPU either way.

---

## Part 2: Every decision so far, and why

### 1. Checked the literature before writing any code
*What:* had four recent papers read (LIBERO-PRO, LIBERO-Plus, LangGap, LIBERO-MAX) and compared them with the plan.
*Why:* a project that unknowingly repeats a published paper is the fastest way to look like you don't follow the field. The check moved the contribution to the four things those papers don't do: which task gets executed instead (a confusion matrix), *when* language starts to affect actions, a trained baseline that can't see language, and statistical power. It also turned up a live disagreement, 44% vs ~91% for SmolVLA on LIBERO-Goal, which became our first hypothesis.

### 2. Wrote a pre-registration before collecting data
*What:* `PREREGISTRATION.md` fixes the questions, conditions, outcome definition, hypotheses and statistics. Committed to git *before any experiment*.
*Why:* if you decide what to measure after seeing results, you can always find *something* that looks significant (the "garden of forking paths"). A dated pre-registration shows reviewers your results weren't cherry-picked. It is rare in applicant projects, and robot-learning researchers who worry about evaluation will notice it. When a change is needed, it goes in the *Deviations log* with a reason, never as a silent edit.

### 3. Chose statistics designed for this situation (`src/vla_audit/stats.py`)
- **Wilson confidence intervals** instead of the textbook "±1.96·√(p(1−p)/n)": the textbook formula breaks down near 0% or 100%, and LIBERO success rates sit near 90–100%.
- **Power analysis / minimum detectable difference:** answers "with 500 episodes, how small a difference can we reliably detect?" Many papers claim 1–2 point improvements that fall inside the noise. We'll quantify that.
- **Exact McNemar test:** for *paired* comparisons, the same episode under two instructions. Pairing removes the variance from init-state difficulty, so it is much more sensitive than comparing two independent success rates.
- **Mutual information (MI)** between instruction and outcome: a single number for "how much does the instruction determine what the robot does?" 0 means language is ignored; 1 means the outcome is fully determined by the instruction. With small samples MI is biased *upward*, which would make language look more important than it is, so we apply a **Miller–Madow correction**. A unit test caught a sign bug here.
- **Cluster bootstrap:** confidence intervals that resample *init states*, not individual episodes, because episodes from the same init state aren't independent.
- **Divergence time with a noise floor:** to say "the instruction changed the actions at step t", we need to know how much actions differ from *noise alone*. Condition C5 runs the same instruction with different noise seeds to measure that floor.
- **Cohen's κ:** when you hand-label failure videos, you'll re-label a random 20% a week later. κ measures whether your labels are consistent, so the failure taxonomy isn't just your impression.

### 4. Built a goal checker that scores *all 10 tasks* (`goals.py`)
*What:* LIBERO only checks the env's own task. We parse all 10 tasks' BDDL goals and evaluate every one at every step.
*Why:* this is what turns "the robot failed" into "the robot did task 8 instead of task 1", which is the core of the confusion matrix and something prior work only describes in prose. *Checked:* all 10 goals resolve against every task's scene, and none is already true at the start, so every hit is caused by the policy.

### 5. Wrote our own rollout loop instead of using `lerobot-eval` (`rollout.py`)
*What:* we reuse LeRobot's exact image and state preprocessing but drive the simulator ourselves.
*Why:* LeRobot's wrapper (a) always gives the env's own instruction, and (b) **silently resets the episode** when the env's own goal is met. In a swap episode (scene from task 1, instruction from task 8), if the robot did task 1 anyway, LeRobot would end and reset the episode, hiding exactly the behaviour we want to measure. Found by reading LeRobot's source, not by guessing.

### 6. Paired seeds across conditions (`conditions.py`)
*What:* episode (task s, init state i) uses the same random seed in every condition.
*Why:* the policy is stochastic. If the standard and swapped episodes used different noise, any difference could be luck. With the same start state and the same noise, the **only** difference is the instruction. That makes the comparison causal and the McNemar test valid.

### 7. Batched execution with per-episode noise, and fixed batch size
*What:* 10 simulations run in lockstep with one batched forward pass. Each episode draws noise from its own seeded generator. Every batch is padded to exactly 10.
*Why:* batching makes the GPU roughly 5–10× more efficient. But the determinism test showed:
- same episode, same batch size → **bit-identical** actions (good);
- batch size 1 vs 2 → actions differ by up to 0.019;
- batch size 2 with different partners → identical again.

So outputs depend on batch *size* (likely reduced-precision GPU/CPU math), not on the other episodes. Fixing the batch size restores exact pairing. This is a finding in its own right: published LIBERO numbers might shift with the evaluation batch size. It's logged in `lab_notebook.md` as a possible side result.

### 8. Batches never mix instructions
*Why:* the model pads text to the longest instruction in the batch, so mixing instructions *could* change inputs. The test couldn't fully rule that out (the two instructions tested were probably the same length), so we remove the possibility. It costs nothing, because conditions are already ordered that way.

### 9. A hand-verification gate for paraphrases
*What:* `run_eval.py` refuses to run the paraphrase condition until `configs/paraphrases.yaml` says `verified: true`.
*Why:* the paraphrases were drafted by an LLM. If one accidentally changed the task's meaning, a "failure" would be our bug, not the robot's. A human check is the minimum standard, and the gate makes it impossible to skip by accident.

### 10. Resumable runs and logged settings
*What:* every episode is appended to `episodes.jsonl` as it finishes; re-running skips finished ones. `run_settings.json` records package versions, GPU and inference settings.
*Why:* Kaggle sessions end after ~12 h, and quotas run out mid-run. Without resumability you'd lose hours of GPU time. Logging the settings is what makes the results reproducible by someone else, which is one of the signals labs look for.

### 11. A local install for debugging only
*What:* LeRobot + LIBERO in WSL (Linux inside Windows), CPU only.
*Why:* the rollout code hooks into LeRobot internals. Each bug found locally costs 30 seconds; on Kaggle, each costs a 10-minute reinstall plus quota. Too slow for experiments (16 s per step, ~80 min per episode), but it caught the auto-reset issue, the batch-size effect and the statistics bug before any GPU time was spent. Two system packages had to be installed for it: Linux headers and Python headers, needed to compile a dependency.

### 12. Unit tests
*What:* 17 tests for the statistics, the outcome rule, condition sizes and seed pairing.
*Why:* a statistics bug silently corrupts every number in the paper, and you'd never notice from the results alone. The tests already caught two bugs.

### 13. Kept the checkpoint's number format (bfloat16), even though it is slow on the T4
*What:* a faster format (float16 autocast, 2.9× faster) was tried and rejected.
*Why:* in a paired re-pilot it dropped success from 42/50 to 24/50 (p ≈ 0.000008), even though per-step actions changed less than a random-seed change. In a closed loop, small *systematic* changes compound over hundreds of steps. The lesson: only closed-loop success validates a change to how the model computes.

### 14. Speed-ups only if every action stays bit-identical (`run_stream`, `run_shards.py`)
*What:* **continuous batching** means that when an episode in the batch of 10 ends, the next queued episode starts in its slot right away. Before, the batch ran until its slowest episode finished, often 300 steps while 9 slots sat idle. In addition, **two processes, one per T4** (Kaggle provides two), each take half of the (scene, instruction) groups.
*Why:* after decision 13, any change to the model's arithmetic needs a full re-validation. Both changes avoid that. The model always sees exactly 10 inputs, and an episode's actions are proven not to depend on its batch partners. `scripts/check_stream.py` confirms identical actions on mixed-length episodes with refills (max |Δa| = 0.0). On Kaggle, the pilot re-run must reproduce all 50 episodes' outcomes *and step counts* exactly.

---

## Part 3: What happens next, and why in that order

1. **Kaggle pilot (50 episodes).** Measures real cost and success rate. *Why first:* everything else depends on it.
2. **C1 standard (500 episodes) → H1.** Does our setup reproduce the published success rate? *Why before anything else:* if our baseline is broken, every swap result is meaningless.
3. **C5 noise floor (150).** Needed to define "divergence" before measuring it.
4. **C2 swap (900), C3 empty (500), C4 paraphrase (500).** The actual experiments.
5. **Language-blind baseline (M0).** Train a small policy that never sees text. Its success rate shows how far vision alone gets, which every other number is compared against.
6. **Analysis → failure video coding → write-up.**
