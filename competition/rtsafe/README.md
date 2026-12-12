# Real-time-safe C++ for Gemma 4

This folder holds the code of our `ft-gemma` submission. We post-train Gemma 4 with Halo so that the C++ it writes
solves the task and is safe to run inside a real-time control loop. The folder holds the verifier that judges an
answer, the tools that make tasks from synthetic kernels and from real repositories, the code that turns verified
answers into training rows, and the evals.

The work builds on [RT-SWE-Bench](https://github.com/andreas-loeffler/rt-swe-bench) (Apache-2.0), a benchmark of
real-time C++ tasks for coding agents that we worked on before. 
We keep its task layout and its allocation check, so our implement and remediate numbers stay comparable with its paper.
Additionally we also improved the metrics used to evaluate real-time safety (e.g. to prevent reward hacking next to more stable evaluation).

## The three verdicts

A test suite alone cannot see that code is unsafe in a control loop, so every answer gets three verdicts:

- **F**: the answer builds and its tests pass.
- **R**: [malloc-guard](https://github.com/intrinsic-ai/malloc-guard) sees no heap allocation inside the guarded
  real-time calls. RT-SWE-Bench uses the same check.
- **R+**: R holds and nothing on the real-time path locks, waits, sleeps, does I/O or frees memory. A hook library
  (`scorer/rtplus/`, built as `librtplus.so`) catches these calls at run time.

For kernels, R+ also runs a static check with libclang (`scorer/static_hazards.py`). It walks every function the
guarded calls can reach. Each container growth call on that path, such as `push_back`, must also run under the guard
at least once, so that malloc-guard judges it.

Model-written code only runs inside a sandbox: `bwrap` without network for kernels, a container without network for
real repositories. The kernel scorer compiles with `-fno-allocation-dce`, because GCC may otherwise delete a `new` and
`delete` pair and R would follow the optimizer (instead of the code as written).

## Task kinds

| Kind | The model starts from | Solved when |
|---|---|---|
| implement | an empty stub | F and R |
| partial | working code with one real-time function body removed | F and R |
| remediate | a working version that allocates on the real-time path | F and R |
| harden | a working version that passes R but locks, waits or does I/O | F and R+ |
| bugfix, feature | a real repository with a planted bug, or before a real change | F and R+ |

Synthetic tasks are single headers (`kernel.hpp`) with a spec and a hidden test. Real tasks come from repositories
with a permissive license.
We strictly separate repository used for training from the ones used for testing.

## What's in that binder?

| Folder | What it does |
|---|---|
| `scorer/` | The verifier for kernels, the R+ hooks, the headers the tests and probes use, and the scorer image |
| `datagen/` | Generates new kernels on a small controller framework, with gates that decide which ones we keep |
| `injector/` | Turns verified kernels into partial, remediate and harden tasks |
| `realcode/` | Makes and scores tasks on real repositories |
| `train/` | Splits, training rows and the text-tower export |
| `eval/` | Asks a model, scores it and compares two models |
| `configs/` | Training configs |

## Run the judged eval

The model runs on a vLLM server in Halo's vLLM image. The eval script runs in Halo's trainer image and does no
inference: it sends each prompt to the server, builds the answer into the hidden test and scores it.

You need the server's address as `VLLM_SERVER_URL`, a folder of tasks in RT-SWE-Bench's kernel layout
([TODO: the Hugging Face address of our eval set]) and these options on the eval's container, because the sandbox
fails to start without them: `--cap-add SYS_ADMIN --cap-add NET_ADMIN --security-opt seccomp=unconfined
--security-opt apparmor=unconfined`.

From the repository root, once per seed:

```bash
VLLM_SERVER_URL=http://<host>:<port>/v1 \
  bash competition/rtsafe/eval/judged_eval.sh <served model name> <seed> <task dir> <output dir>
```

The script installs `libclang==18.1.1`, builds malloc-guard and `librtplus.so` into the output folder and writes
`summary.json` and `results.jsonl` to `<output dir>/seed_<seed>/`.

On your own machine, `eval/vllm_serve.sh` serves a model folder and runs one command against it, and
`eval/run_kernel_eval.sh` runs the eval in the scorer image for each seed you name:

```bash
docker build -t rtsafe-scorer:halo-1.3.1 competition/rtsafe/scorer
GPUS=0 bash competition/rtsafe/eval/vllm_serve.sh <model dir> <served name> 1 32768 \
  bash competition/rtsafe/eval/run_kernel_eval.sh <served name> C0 <task dir> <output dir> 0 1 2
```

## Real-code tasks

`realcode/` holds one folder per repository family under `targets/` (Ruckig, Q, Sophus, and the ros2_control family in
`realcode/` itself). Each has a Docker image at a pinned commit and probes, small programs that run the library's
real-time calls under the guard. Coverage of the tests and probes tells us which functions run in every cycle. From
those functions we make three kinds of tasks:

- `partial_tasks.py` removes one function body.
- `bug_tasks.py` changes one spot with a fixed rule, such as swapped arguments or a dropped sign. No model is involved.
- `issue_tasks.py` mines bug fixes and features from the git history.

`validate.sh` keeps a task only if its start state fails and the original code passes F, R and R+. Issue texts show the
failed tests or a report written from them. They never name the changed function.

To score a model, export the tasks, ask in Halo's trainer image, and score on a host with Docker:

```bash
python3 -m competition.rtsafe.eval.repo_tasks --benchmark <folder with tasks/> --tasks <id,...> --out tasks.jsonl
python -m competition.rtsafe.eval.repo_files_ask --tasks tasks.jsonl --model <served name> --format edits \
  --conditions C0 --out <answers dir>
python3 -m competition.rtsafe.eval.repo_files_score --benchmark <folder with tasks/> \
  --scorer competition/rtsafe/realcode/scripts/evaluate.sh --out <answers dir>
```

The model answers with SEARCH/REPLACE edits. `--thinking` lets Gemma 4 reason first, and the server then needs
`SERVER_ARGS="--reasoning-parser gemma4"`. The task sets themselves are not in this folder. [TODO: their Hugging Face
address]

## Make training rows

Rows come only from answers the verifier passed. All commands take `--help`.

| Script | Rows |
|---|---|
| `train/splits.py` | Splits kernels into train, dev and test by concept, so near duplicates stay on one side |
| `train/sft_data.py` | Verified kernel answers |
| `train/edit_rows.py` | Verified edit answers on real code, with the model's short explanation |
| `train/agent_rows.py` | Solved agent episodes as multi-turn SFT rows or offline GRPO groups |
| `train/grpo_data.py` | Offline GRPO groups from several answers to one task, with a graded reward |
| `train/kernel_bugs.py` | Planted-bug kernels that score in seconds |
| `train/replay_rows.py` | General prompts answered by the base model itself, against forgetting |

The injector builds its tasks in rungs of rising difficulty:

```bash
python -m competition.rtsafe.injector.build_ladder --kernels <kernel dir> --malloc-guard /opt/malloc_guard --out <dir>
```

| Rung | What it adds |
|---|---|
| `hidden_1` | one allocation on every cycle, hidden behind a getter, a parameter type or a log message |
| `rare_1` | one allocation that happens on some cycles only |
| `multi_2`, `multi_3` | two or three allocation sites, at least one of three rare |
| `sized_1`, `sized_3` | `hidden_1` and `multi_3` in a longer file with unused classes of the same domain |
| `hazard_1` | one lock, blocking call or rare print, with no allocation |
| `partial_1` to `partial_3` | one to three real-time method bodies removed |

## Train

Gemma 4 has 262,144 tokens in its vocabulary, so the logits of a 13,600-token row alone need about 14 GB. Halo's fused
loss avoids them, and this branch makes it work for Gemma 4 (see below). It needs a text-only checkpoint:

```bash
python -m competition.rtsafe.train.text_tower --input_dir <Gemma 4 checkpoint> --output_dir <text checkpoint>
whitehalo launch sft <copy of a config with your rows> --gpus 0 -- \
  --model_name_or_path=<text checkpoint> --output_dir=<adapter dir>
```

`configs/sft-gemma4-e4b-rtsafe-lora.yaml` trains the E4B and `configs/sft-gemma4-12b-rtsafe-qlora.yaml` the 12B.
`configs/offline-grpo-gemma4-e4b-rtsafe-lora.yaml` runs offline GRPO on graded groups. After training,
`scripts/after_training/merge_peft_adapters.py` merges the adapter and
`scripts/after_training/reattach_vision_tower.py` puts the other towers back for serving.

[TODO: the final recipe, its command and its results]

## Changes to Halo

- Fused loss for every Gemma 4 text tower: the fused cross-entropy now applies Gemma's logit softcap, and the 12B
  (`gemma4_unified_text`) has its own kernel spec. With it, a QLoRA step of the 31B on 13,600-token rows peaks at 39 GB
  on one RTX 6000 Ada. Without it the same step runs out of the card's 48 GB.
- Offline GRPO on multi-turn completions: the loss now covers only the assistant's own turns. Before, it also trained
  the model to write the tool results, which were 15.5% of the completion tokens in the 16 agent groups we checked.

## Check the verifier

After any change to the scorer, its headers or `librtplus`, score RT-SWE-Bench's kernels again in the scorer image and
compare with the stored verdicts:

```bash
python -m competition.rtsafe.scorer.check_stored_verdicts --kernels <rt-swe-bench>/synthetic/dataset/kernels \
  --malloc-guard /opt/malloc_guard --out <results.jsonl>
```

It exits with status 1 when any verdict differs. On 11 December 2026 all 521 stored verdicts matched.

## What it builds on

- RT-SWE-Bench (Apache-2.0): the task layout, the synthetic kernels and the agent harness. Some of its synthetic
  kernels are in our training split. Its real repository tasks are used only for testing.
- malloc-guard by Intrinsic (Apache-2.0), built from source at commit `cb7c4459`.
- libclang 18.1.1 from PyPI.
- The mined repositories: Ruckig (MIT), Q (MIT), Sophus (MIT) and the ros2_control family (mostly
  Apache-2.0).
