# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-31B-it
- Our adapter: https://huggingface.co/BenjaminBruenau/gemma-4-31b-rt-swe-lora
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: modal, nebius, white-circle
- Team lead: @BenjaminBruenau
- Branch of the public fork that holds the final code: work

## What changed and why

A real-time loop, for example the one that moves a robot, must not ask for memory, take a lock or print. Each of these can
block it for an unknown time. Tests do not see such calls, so coding agents leave them in.

We post-trained Gemma 4 31B with LoRA and Halo. **SFT** on 509 rows: the model's own solved agent sessions in eight C++
libraries, its own right answers to questions whose answers we measured, its own exact edits and general answers. Then
**offline GRPO** on 94 sessions in 26 groups: the same task, solved in some tries and not in others. The verifier builds the
code, runs hidden tests and counts allocations, locks, waits and output in the loop.

## Result

Our eval is **RT-SWE-Bench**: 162 tasks for coding agents in ten real C++ libraries, none of them in a training row. Tasks
solved, seeds 0, 1 and 2:

| Level | Tasks | Base solves | Ours solves |
|---|---|---|---|
| Easy | 60 | 44, 51, 46 | 47, 46, 47 |
| Medium | 28 | 15, 16, 19 | 18, 18, 18 |
| Hard | 52 | 20, 22, 22 | 26, 22, 22 |
| Super hard | 22 | 1, 1, 1 | 1, 1, 0 |
| All | 162 | 80, 90, 88 | 92, 87, 87 |
| **What the eval command runs:** hard and super hard in four libraries | 45 | 18, 19, 19 | 20, 21, 17 |
| What it runs with `LEVELS=all` | 121 | 71, 81, 77 | 77, 78, 75 |

All 162 tasks: +1.6 points, 95% interval -2.6 to +5.7, drawn over groups of related tasks. The interval includes zero, so this is no proven gain over all tasks. The clearest gain is on hidden causes, what we trained for: 20 of 57 sessions, base 13. Most of it comes from seed 0 (by seed: ours 9, 5, 6, base 3, 5, 5).

## How to reproduce

Training, two B200s, 120 minutes (SFT 38, GRPO 65, the rest is the download and the merge), in Halo's trainer image:

```bash
hf download BenjaminBruenau/rt-swe-train-traces --repo-type dataset --local-dir ../rt-swe-rows && \
  bash competition/rtsafe/train/train_31b.sh ../rt-swe-rows ../rt-swe-out
```

Eval, one B200, 32 cores, 128 GB of free memory, 200 GB of disk, 72 minutes per seed (measured on one H200). **It runs 45 of the 162 tasks**, the
hard and super hard ones of four libraries. 41 tasks need Docker images of their own. The other 121 (`LEVELS=all`) can take
longer than your two hours. So compare its result with the row "What the eval command runs" and not with all 162. The
command prints our numbers for the same tasks beside its own, and `competition/rtsafe/eval/our_results.csv` holds our result
for every task and seed.

```bash
# the server, in Halo's vLLM image
vllm serve google/gemma-4-31B-it --max-model-len 131072 --enable-prefix-caching --language-model-only \
  --reasoning-parser gemma4 --enable-auto-tool-choice --tool-call-parser gemma4 \
  --enable-lora --max-lora-rank 128 --lora-modules rt-swe-lora=BenjaminBruenau/gemma-4-31b-rt-swe-lora
# the eval, in Halo's trainer image with --cap-add SYS_ADMIN --cap-add NET_ADMIN --security-opt seccomp=unconfined
# --security-opt apparmor=unconfined
hf download BenjaminBruenau/rt-swe-bench tasks.tar.gz --repo-type dataset --local-dir ../rt-swe-bench
tar -xzf ../rt-swe-bench/tasks.tar.gz -C ../rt-swe-bench
VLLM_SERVER_URL=http://<host>:8000/v1 bash competition/rtsafe/eval/judged_eval.sh \
  <rt-swe-lora or google/gemma-4-31B-it> <seed> ../rt-swe-bench <output dir>
```

## What it builds on

[RT-SWE-Bench](https://github.com/andreas-loeffler/rt-swe-bench) (the team lead is one of its authors),
[malloc-guard](https://github.com/intrinsic-ai/malloc-guard), prompts of
[SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) and the open C++ libraries named in `submission.yaml`.

## Limits

No gain on the benchmark's features 51 of 90 (base 56), joined hidden causes 0 of 21 (base 0), maintainers' changes of 2026 6 of 57 (base 6), planted faults 85 of 114 (base 90) tasks, seeds 0, 1 and 2. One of its solved tasks with seed 0, its only super hard one, passes the hidden tests without the FFT that the task asks for. The check sees only code that a test program of the loop runs. It counts calls and does not measure time. We tested
C++ only. The model learned only from its own work, so training tasks that it never solved could not teach it anything new.

Limitations are in more detail in our writeup.

## Acknowledgment

- Rules read and accepted by: @BenjaminBruenau, 2026-12-10
