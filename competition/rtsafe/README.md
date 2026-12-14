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

The eval has three parts. The first one is the main result:

| Part | What the model does |
|---|---|
| Agent | It works in a real C++ library as an engineer would: it searches, reads, edits, builds and runs the library's own tests. It adds features, writes functions, fixes bugs and removes allocations and locks. Some tasks need changes in several files |
| Single answers | It gets the files and answers once, on more tasks from the same libraries |
| Kernels | It answers once on small real-time classes |

A session or an answer counts if the hidden tests pass and the code stays free of allocations, locks, waits and output in
the real-time loop. The agent never sees the hidden tests or what the guard counted.

The libraries are Sophus (rotations and poses), `control_toolbox`, `kinematics_interface` and the UR driver's controllers
on ROS 2 Jazzy. No training row comes from them, and no kernel of the last part is in the training split. Every real-code
task has a label for its kind, for how much its text leaves open (`ambiguity`) and for how hard it is (`difficulty`,
measured with the untouched E4B and 12B, which are not part of the comparison).

The agent thinks and calls tools, so the server needs Gemma 4's parsers and a long window. We start vLLM with
`--reasoning-parser gemma4 --enable-auto-tool-choice --tool-call-parser gemma4 --max-model-len 131072`.

You need the server's address as `VLLM_SERVER_URL`, a data folder with `agent/`, `real/` and `kernels/`
([TODO: the Hugging Face address of our eval set]) and these options on the eval's container, because the sandbox
fails to start without them: `--cap-add SYS_ADMIN --cap-add NET_ADMIN --security-opt seccomp=unconfined
--security-opt apparmor=unconfined`.

From the repository root, once per seed:

```bash
VLLM_SERVER_URL=http://<host>:<port>/v1 \
  bash competition/rtsafe/eval/judged_eval.sh <served model name> <seed> <data dir> <output dir>
```

The script first installs what Halo's image lacks: `libclang==18.1.1`, malloc-guard with our hooks, colcon, Sophus, ROS
2 Jazzy and the three ROS libraries. That needs the internet and took 151 seconds on our machine. ROS comes from its
package snapshot of 16 November 2026, so the versions stay the same. If ROS's server does not answer, the script says so
and leaves the ROS tasks out of the first two parts.

It writes one `summary.json` per part to `<output dir>/seed_<seed>/agent/`, `real/` and `kernels/`. The first two have a
line per repository, kind, ambiguity and difficulty, and one for all tasks together.

On your own machine, `eval/vllm_serve.sh` serves a model folder and runs one command against it, and
`eval/run_kernel_eval.sh` runs the eval in the scorer image for each seed you name:

```bash
docker build -t rtsafe-scorer:halo-1.3.1 competition/rtsafe/scorer
GPUS=0 bash competition/rtsafe/eval/vllm_serve.sh <model dir> <served name> 1 32768 \
  bash competition/rtsafe/eval/run_kernel_eval.sh <served name> C0 <task dir> <output dir> 0 1 2
```

## Real-code tasks

`realcode/` holds one folder per library under `targets/`. A library is on one side only:

| Side | Libraries |
|---|---|
| Training | Ruckig, Q, RTNeural, Box2D, GeographicLib, qpmad, RBDL and ReactPhysics3D |
| Quick test of a trained model on libraries it has not seen | iir1 and kalman, drawn by lot |
| Benchmark | Sophus, NeuralAmpModelerCore, PX4, F Prime, the NVIDIA Aerial framework and the ros2_control family (in `realcode/` itself) |

Each has a Docker image at a pinned commit and probes, small programs that run the library's
real-time calls under the guard. Where a library has few tests, its probes also add up the results of the loops and fail
when a sum changes (`scorer/include/rtswe_eval/library_probe.hpp`). Coverage of the tests and probes tells us which functions run in every cycle. From
those functions and from the files around them we make the tasks:

- `partial_tasks.py` removes one function body.
- `bug_tasks.py` changes one spot with a fixed rule, such as swapped arguments or a dropped sign. No model is involved.
- `hazard_tasks.py` puts an allocation, a lock or a log call into a function. The tests still pass, only the guard sees it.
- `joined_tasks.py` joins two or three of these faults in different files into one task. Each fault alone breaks it, so
  half of the work does not count.
- `issue_tasks.py` mines bug fixes and features from the git history.
- `feature_writer.py` lets a strong model add a new feature to a library, with hidden tests, a real-time loop and the task
  text. `feature_checks.py` keeps it only if the author's code passes three times, the library without it fails and the
  tests notice at least 70% of the mistakes that fixed rules plant in it.
- `maintainer_features.py` lets a strong model take a feature out of today's library that its maintainers added. Their
  code is the reference and their tests are the hidden tests.
- `report_writer.py` turns a real-time problem of a library into a task: one that its maintainers fixed, taken back out of
  today's code, or one that the code still has.
- `unsafe_tasks.py` starts from code for a feature that passes every test and still allocates or locks.
- `hidden_causes.py` starts from clean code and puts back two to four separate causes of allocations, most of them inside
  a call to another library. A strong model writes them, and each one has to pass all tests and be unsafe on its own. So an
  answer that repairs only what shows passes the tests and stays unsafe.
- `join_hidden.py` puts the causes of two or three of these tasks into one library at once, with the tests and loops of
  all of them. No model is involved.
- `commit_tasks.py` turns a recent change of the maintainers into a task, also a large one over many files. Their code is
  the reference and their tests are the hidden tests. A strong model writes only the task text and the real-time loop.
- `heap_facts.py` and `cause_reviews.py` make short questions with a measured answer: which of these small functions take
  heap memory in every cycle, and which lines of this library code do. `graded_answers.py` asks a model, grades by a fixed
  rule and turns right answers into training rows. An answer is right only if it names every place and no other one.
- `edit_practice.py` makes short exercises in exact edits. The 31B often takes the tab behind the line number of a file
  listing for a part of the line, so its edits fail in code that is indented with tabs.
- `test_writer.py` lets a strong model write hidden tests for functions whose own tests are weak.
- `more_cases.py` adds test cases to a task whose tests miss too many planted mistakes. The right code has to pass them
  three times, and `task.json` names every added case.

Choose a strong model for these steps that you do not compare on the tasks.

`validate.sh` keeps a task only if its start state fails and the original code passes F, R and R+. Issue texts show the
failed tests, a report written from them or the guard's counters. They never name the changed function.

To score a model, export the tasks, ask in Halo's trainer image, and score on a host with Docker:

```bash
python3 -m competition.rtsafe.eval.repo_tasks --benchmark <folder with tasks/> --tasks <id,...> --out tasks.jsonl
python -m competition.rtsafe.eval.repo_files_ask --tasks tasks.jsonl --model <served name> --format edits \
  --conditions C0 --out <answers dir>
python3 -m competition.rtsafe.eval.repo_files_score --benchmark <folder with tasks/> \
  --scorer competition/rtsafe/realcode/scripts/evaluate.sh --out <answers dir>
```

To let it work as an agent instead, run this on a host with Docker, in a Python environment with the `openai` package:

```bash
VLLM_SERVER_URL=http://<host>:<port>/v1 python -m competition.rtsafe.realcode.agent --benchmark <folder with tasks/> \
  --model <served name> --check tests --tools fixed --thinking --out <sessions dir>
```

Every reply and every check result is on disk before the session goes on (`session_journal.py`), so the same command goes
on where a broken session stopped. Three options help a model in sessions that become training rows. `--advice` ends the
instructions with a private note. `--early` ends the result of the third reply with private words, for a model that forgets
the note. `--coach` ends the first clean checks with private words, at the moment when a model tends to stop, and puts edits
right whose lines are all indented by the same amount too much or too little. `train/session_rows.py` takes these texts out
of the rows, with every sentence of the reasoning that speaks of them or quotes them. Never use these options to measure a
model.

Every check starts a container that compiles C++. `DOCKER_OPTIONS` sets its limits, for example
`DOCKER_OPTIONS="--cpus 8 --memory 32g"`, and `--jobs` sets how many run at once.

`rt_swe_bench_agent.py` runs the same agent on RT-SWE-Bench's real repository tasks, scored by the benchmark's own script.

For single answers the model writes SEARCH/REPLACE edits. `--thinking` lets Gemma 4 reason first, and the server then needs
`SERVER_ARGS="--reasoning-parser gemma4"`. The task sets themselves are not in this folder. [TODO: their Hugging Face
address]

## Make training rows

Rows come only from answers the verifier passed, and they hold the model's own words. We ask the model in one of ten
answer formats, drawn per task (`eval/answer_formats.py`), and its verified answer goes into the row unchanged.
Earlier sets rewrote answers into other formats, and the E4B trained on them solved fewer held-out real-code tasks than
its base. All commands take `--help`.

| Script | Rows |
|---|---|
| `train/splits.py` | Splits kernels into train, dev and test by concept, so near duplicates stay on one side |
| `train/kernel_bugs.py` | No rows: exports the kernel tasks and planted-bug kernels in the form of real-code tasks |
| `train/edit_rows.py` | Verified single answers on kernels and real code, word for word |
| `train/session_rows.py` | Whole solved agent sessions (`eval/kernel_agent.py`, `realcode/agent.py`), with tool names drawn per task |
| `realcode/second_look.py` | No rows: new ends for agent sessions in which the model searches once more when the tests pass |
| `realcode/graded_answers.py` | Right answers to the measured questions about heap memory |
| `realcode/edit_practice.py` | Exact edits in real files, checked against the file as it should be |
| `train/session_groups.py` | Offline GRPO groups from several agent sessions on one task, graded by how each one ended and by the share of the causes it repaired |
| `train/agent_rows.py` | Offline GRPO groups from episodes of RT-SWE-Bench's agent, and those episodes scored under R+ |
| `train/grpo_data.py` | Offline GRPO groups from several answers to one task, with a graded reward |
| `train/replay_rows.py` | General prompts answered by the base model itself, with or without thinking, against forgetting |
| `train/mix_rows.py` | One shuffled set from all of these, with a chosen share of replay rows and a limit for each library |

`train/build_rows.sh` builds the 31B's whole set in one command, from the sessions and answers that the untouched 31B wrote.
It holds the numbers we used, and `train/private_words/` the texts that helped the model in its sessions. No row holds them:

```bash
bash competition/rtsafe/train/build_rows.sh <data folder> <output folder>
```

[TODO: the Hugging Face address of the data folder]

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

`configs/sft-gemma4-e4b-rtsafe-lora.yaml` trains the E4B on one 48 GB GPU and `configs/sft-gemma4-31b-rtsafe-lora.yaml`
the 31B on two 180 GB GPUs, both on full bf16 weights. Its rows are whole agent sessions of up to 40,000 tokens, rows
under 11,000 tokens also fit on two 80 GB GPUs. `train/modal_sft.py` trains the 31B on one or two B200s on Modal and
holds the command in its first lines.
`configs/offline-grpo-gemma4-e4b-rtsafe-lora.yaml` runs offline GRPO on graded groups. The 31B has the same config
(`configs/offline-grpo-gemma4-31b-rtsafe-lora.yaml`), and `train/modal_sft.py --method grpo/offline` runs it on one or two
B200s. With `--start` it goes on from the adapter of an earlier run, which it merges into the weights first.

After training, vLLM serves the adapter beside the untouched model. Two adapters that were trained one after the other
become one for the untouched model, so nobody has to load merged weights:

```bash
python -m competition.rtsafe.train.join_adapters --adapters <SFT adapter> <GRPO adapter> --out <folder>
```

`scripts/after_training/merge_peft_adapters.py` merges an adapter into the weights instead, and
`scripts/after_training/reattach_vision_tower.py` then puts the other towers back for serving.

[TODO: the final recipe, its command and its results]

## Changes to Halo

- Fused loss for every Gemma 4 text tower: the fused cross-entropy now applies Gemma's logit softcap, and the 12B
  (`gemma4_unified_text`) has its own kernel spec. With it, a LoRA step of the 31B on full bf16 weights and
  10,800-token rows just fits on two 80 GB A100s, with about 2 GB left on the fuller card. The logits it avoids would
  take 11 GB more.
- Offline GRPO on multi-turn completions: the loss now covers only the assistant's own turns. Before, it also trained
  the model to write the tool results, which were 15.5% of the completion tokens in the 16 agent groups we checked.
- Offline GRPO with LoRA can read the KL reference from the dataset (`supplied_reference_logps`) instead of running the
  base model at every step. `scripts/before_training/score_offline_grpo_reference.py` asks a vLLM server for the scores.
  On 47 groups of agent sessions (E4B, one RTX 6000 Ada, one run each) training took 411 s instead of 511 s.

- Faster attention for Gemma 4's long rows: its global layers have heads 512 wide, which no flash kernel takes, so rows
  past a 2 GiB score budget ran on a slow kernel. They now run as matmuls in tiles that skip the masked half and save no
  scores (`halo/models/attention/sdpa_flex_sliding.py`). On one B200, four steps of 31B LoRA SFT on rows of up to 40,638
  tokens took 159 s instead of 350 s, with a mean loss of 0.2178 and 0.2179 (one run each).

## Check the verifier

After any change to the scorer, its headers or `librtplus`, score RT-SWE-Bench's kernels again in the scorer image and
compare with the stored verdicts:

```bash
python -m competition.rtsafe.scorer.check_stored_verdicts --kernels <rt-swe-bench>/synthetic/dataset/kernels \
  --malloc-guard /opt/malloc_guard --out <results.jsonl>
```

It exits with status 1 when any verdict differs. On 12 December 2026 all 521 stored verdicts matched.

## What it builds on

- RT-SWE-Bench (Apache-2.0): the task layout, the synthetic kernels and the agent harness. Some of its synthetic
  kernels are in our training split. Its real repository tasks are used only for testing.
- malloc-guard by Intrinsic (Apache-2.0), built from source at commit `cb7c4459`.
- libclang 18.1.1 from PyPI.
- The mined repositories: Ruckig (MIT), Q (MIT), RTNeural (BSD-3-Clause), Box2D (MIT), GeographicLib (MIT), qpmad
  (Apache-2.0), RBDL (zlib), ReactPhysics3D (zlib), iir1 (MIT), kalman (MIT), Sophus (MIT), the ros2_control family
  (mostly Apache-2.0), NeuralAmpModelerCore (MIT), PX4 (BSD-3-Clause), F Prime (Apache-2.0) and the NVIDIA Aerial
  framework (Apache-2.0).
