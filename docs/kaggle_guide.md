# Running the experiments on Kaggle, step by step

## What it costs

**$0.** Kaggle gives free GPU time to any phone-verified account. No credit card is involved.

| Resource | Free limit (check Kaggle's current numbers) | What it means here |
|---|---|---|
| GPU quota | ~30 GPU-hours **per week**, resets weekly | The main budget constraint |
| Session length | up to ~12 h per run | One condition (500–900 episodes) may need 1–2 runs; runs resume automatically |
| Disk | ~20 GB in `/kaggle/working` | Results are small, about 100 MB per 1,000 episodes |

**Estimated GPU time (to be replaced by the pilot's measurement):**
- Each control step needs one forward pass of a ~450M-parameter model on 10 episodes at once, plus physics and rendering for 10 sims. Roughly **0.5–1 s per step**.
- A batch runs until its slowest episode ends, which is often the 300-step limit, so about **20–30 s per episode**.
- All 2,550 pre-registered episodes would then take about **15–20 GPU-hours**, roughly one week of free quota.
- The language-blind baseline adds a few hours of training later.

The pilot (step 5 below) measures the real number. If it comes in much higher, the pre-registration already says what to cut first: the swap condition drops from 10 to 5 init states per pair.

**If Kaggle isn't enough:** Google Colab's free T4 also works, but its limits are less predictable. A paid option is Colab Pay-As-You-Go, where about $10 buys roughly 50 T4-hours (prices change; check). You shouldn't need it.

---

## One-time setup (about 10 minutes)

1. **Create an account** at kaggle.com.
2. **Verify your phone:** profile picture → *Settings* → *Phone verification*.
   *Why:* Kaggle only allows GPU access and internet access inside notebooks for verified accounts, to prevent abuse. We need internet to download the code, the model (from Hugging Face) and the simulator assets.
3. **Make the GitHub repo public**, or keep it private and see the note at the end.
   *Why:* the notebook downloads the code with `git clone`. A public repo needs no password, and it's going in your portfolio anyway.

## First session: check everything works and measure cost (interactive, about 1 h)

4. **Import the notebook.** On kaggle.com: *Create* → *New Notebook*. Then in the notebook: *File* → *Import Notebook* → upload `notebooks/kaggle_eval.ipynb` from this repo (or paste its GitHub URL).
5. **Turn on the GPU and internet.** In the right panel, *Session options*: *Accelerator* = **GPU T4 x2**, *Internet* = **On**.
   *Why T4:* it has 16 GB of GPU memory, plenty for a 450M model. Our code uses one of the two GPUs. A P100 also works.
6. **Leave `RUN_PILOT = True`** in cell 1 and run the cells one at a time (Shift+Enter):

| Cell | What it does | Why | What you should see |
|---|---|---|---|
| 1 Setup | Downloads the code, builds an isolated Python 3.10 environment with LeRobot + LIBERO, picks a working renderer (5–10 min) | Kaggle machines start empty each session. Kaggle's own Python 3.13 crashes the simulator, so we use the 3.10 setup that was tested locally | `python 3.10.x \| lerobot 0.4.4 \| torch 2.10.0+cu126 \| … \| cuda True Tesla T4`, then a `RENDERER=` line |
| 2 Restore | Copies earlier results if attached | Lets long runs continue across sessions | `no previous results` the first time |
| 3 Smoke test | 2 episodes × 20 steps | Catches setup problems (rendering, GPU) in ~2 min instead of after an hour | Two lines ending `-> none in 20 steps`. "none" is expected, since 20 steps is too short to finish a task |
| Determinism | Same episode, different batch partners | Our comparisons need paired episodes to see the same randomness | Last line `... max\|dA\| = 0.0 <- must be 0` |
| Pilot | 50 real episodes (5 per task) | Measures cost per episode and gives a first success rate | Lines like `standard\|3\|0\|3\| -> instructed in 143 steps` |
| Pilot summary | Success rate and projected GPU-hours | Decides whether the full plan fits the quota | e.g. `success 0.84 \| mean s/episode 24.0` |

7. **Send me the output of the determinism and pilot-summary cells.**
   *Why:* if the success rate is far below the published ~90% (for example around 44%, LangGap's number), something differs from the reference setup. We have to find it *before* running anything else, or every later number is suspect. That is hypothesis H1 in the pre-registration.

## Later sessions: the full runs (background, no browser needed)

8. Set `RUN_PILOT = False` in cell 1, and set `CONDITION` in the full-conditions cell (start with `"standard"`).
9. Click **Save Version** (top right) → **Save & Run All (Commit)** → *Save*.
   *Why:* an interactive session stops when you close the tab or go idle. A committed run executes the whole notebook on Kaggle's servers for up to 12 h, and the files in `/kaggle/working` are kept as that version's **Output**.
10. **To continue an unfinished condition, or start the next one:** in the notebook editor, *Add Input* → *Your Work* → this notebook (its latest version). Cell 2 then copies the previous `outputs/` folder in, and `run_eval.py` skips every episode already done. Change `CONDITION` if needed, then Save & Run All again.
11. **Download the results** from the version's *Output* tab (`outputs.zip`). Unzip into the repo's `outputs/` folder on your PC for analysis. That folder is git-ignored; the raw logs get published separately at the end.

**Condition order:** `standard` → `noise` → `swap` → `empty` → `paraphrase` (only after you set `verified: true` in `configs/paraphrases.yaml`).

## Troubleshooting

- **`git clone` fails:** the repo is private, or internet is off. Make it public, or add a GitHub token as a Kaggle *Secret* and change the URL to `https://<token>@github.com/...`. Never paste a token into the notebook itself.
- **Exit code 139 (segfault) when envs are built:** the simulator's renderer is broken. Cell 1 auto-picks a working one (its output shows `RENDERER=egl` or `RENDERER=osmesa`). If it fails with "no working renderer", send me the cell output.
- **`CUDA out of memory`:** lower `--batch-size` to 5. Use the same value for every condition, since action values depend slightly on batch size (see `lab_notebook.md`).
- **Quota exhausted:** wait for the weekly reset. Nothing is lost, because runs resume.
