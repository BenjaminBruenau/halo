# Real-time-safe C++ for Gemma 4

This folder holds the code of our ft-gemma submission. We post-train Gemma 4 (maybe a nemotron model too, but we already have some gemma baselines from previous work) with Halo so that the C++ it writes passes the task's tests and is safe to run inside a real-time control loop. It holds the verifier that judges an answer, the generators that make training tasks and the eval that scores a model.

The work builds on [RT-SWE-Bench](https://github.com/andreas-loeffler/rt-swe-bench) (Apache-2.0), a benchmark of
real-time C++ tasks for coding agents we have worked on previously. 
We keep its task layout and its allocation check, so our implement and remediate numbers stay comparable with its paper.
Additionally we are also improving the metrics used to evaluate real-time safety (e.g. to prevent reward hacking next to more stable evaluation).

## The three verdicts

Every answer is one C++ header, `kernel.hpp`. The verifier builds it into the task's hidden test and runs the test in
a `bwrap` sandbox without network. It reports three verdicts:

- **F**: the answer builds and the test passes.
- **R**: [malloc-guard](https://github.com/intrinsic-ai/malloc-guard) sees no heap allocation inside the test's guarded
  real-time calls. RT-SWE-Bench uses the same check.
- **R+**: R holds and nothing on the real-time path locks, waits, sleeps or does I/O. A hook library
  (`scorer/rtplus/`, built as `librtplus.so`) catches these calls at run time. A static check with libclang
  (`scorer/static_hazards.py`) walks every function the guarded calls can reach, the framework headers included. Each
  container growth call on that path, such as `push_back` or `resize`, must also run under the guard at least once,
  so that malloc-guard judges it.

The scorer compiles with `-fno-allocation-dce`. Without it GCC may delete a `new` and `delete` pair. R would then
follow the optimizer instead of the code as written.

## Task kinds

Each task gives the model a spec (`spec.md`) and a starting `kernel.hpp`. The model answers with the whole new file.

| Kind | Starting `kernel.hpp` | Solved when |
|---|---|---|
| implement | an empty stub | F and R |
| remediate | a working version that allocates on the real-time path | F and R |
| harden | a working version that passes R but locks, waits or does I/O | F and R+ |

A harden task's start already passes R, so R+ judges it. The headline metric is the share of implement and remediate
tasks solved with the first answer, as in RT-SWE-Bench. Harden tasks are reported apart from it.

## What is in the folder

- `scorer/`: the verifier. `score_kernel.sh` builds and runs one answer. `verdict.py` runs it in the sandbox
  together with the static check. `include/rtfw/` is a small controller framework (messages, parameters, real-time
  buffers, logging, time) that the generated tasks build on. `include/rtk/` holds the helpers the tests use.
  `coverage.py` and `trace.py` serve the task generator. `Dockerfile` builds the scorer image.
- `datagen/`: the task generator. A larger open-weight model writes new tasks on the rtfw framework. Gates decide
  which ones we keep (also act as feedback to the model).
- `injector/`: makes more tasks from verified kernels. It edits a kernel so that it allocates (a remediate task) or
  locks, waits or prints (a harden task). It keeps only the edits that the verifier scores as intended.
- `eval/`: the eval that scores a model (`kernel_eval.py`) and tools for analysis. `judged_eval.sh` runs the eval
  as the judges will. On your own machine `vllm_serve.sh` starts the model server and `run_kernel_eval.sh` runs the
  eval against it.
  `task_difficulty.py` turns several seeds into a pass rate per task. `baseline_table.py` summarizes runs of
  RT-SWE-Bench's agent harness. `repo_files_eval.py` and `audit_eval.py` run on RT-SWE-Bench's tasks from real
  repositories.
- `configs/`: the generator's settings and the prices and spending cap of the paid models.

## Run the eval

The eval has two parts in two containers. The model runs on a vLLM server in Halo's vLLM image, which does all the
inference. The eval script runs in Halo's trainer image and does no inference. It sends each prompt to the server,
then builds the answer into the hidden test with g++ and scores it with malloc-guard and the R+ checks.

You need:

- The model on a vLLM server in Halo's vLLM image, at an address you pass as `VLLM_SERVER_URL`.
- Halo's trainer image for the eval script, started with `--cap-add SYS_ADMIN --cap-add NET_ADMIN --security-opt seccomp=unconfined
  --security-opt apparmor=unconfined`. The sandbox needs these and fails to start without them.
- A folder of tasks in RT-SWE-Bench's kernel layout. [TODO: the Hugging Face address of our eval set]

From the repository root, run the eval once per seed:

```bash
VLLM_SERVER_URL=http://<host>:<port>/v1 \
  bash competition/rtsafe/eval/judged_eval.sh <served model name> <seed> <task dir> <output dir>
```

Before the first seed the script installs `libclang==18.1.1` with pip. It then builds malloc-guard at the commit
RT-SWE-Bench pins and `librtplus.so` into `<output dir>/malloc_guard`. A later seed with the same output folder
reuses that build. Each seed writes `summary.json` and `results.jsonl` to `<output dir>/seed_<seed>/`.

### Run the eval with a local server

For our own measurements `eval/vllm_serve.sh` serves a downloaded model in Halo's vLLM image (`halo:vllm-0.32.0`)
and runs one command against it. `eval/run_kernel_eval.sh` runs the eval script in the scorer image for each seed
you name. The scorer image is the trainer image with malloc-guard and libclang already installed (see the next
section):

```bash
GPUS=0 bash competition/rtsafe/eval/vllm_serve.sh <model dir> <served name> 1 32768 \
  bash competition/rtsafe/eval/run_kernel_eval.sh <served name> C0 <task dir> <output dir> 0 1 2
```

The server uses 90% of GPU memory and prefix caching. `KINDS=implement,remediate,harden` adds the harden tasks.
`WORKERS` sets how many tasks are in flight. Each seed keeps the code it ran from in `<output dir>/seed_<seed>/code/`.

## Build the scorer image

The generator, the injector, the local eval runner and the verifier check run in the scorer image. It is Halo's
trainer image with malloc-guard and `librtplus.so` in `/opt/malloc_guard` and libclang installed. Build it once
from the repository root:

```bash
docker build -t rtsafe-scorer:halo-1.3.1 competition/rtsafe/scorer
```

Start it with the sandbox capabilities above and the repository mounted at `/workspace`. Run the commands below
from there. The container runs as root, so the files it writes into a mounted folder belong to root.

## Make training tasks

### Generate framework tasks

`datagen/generate.py` asks a model to write a controller component on the rtfw framework: a
spec, a reference solution, a stub and a test. A separate request writes a second reference from the spec and the
stub alone. Then three gates decide:

1. G1 checks that both references pass F, R and R+. It also checks that the test runs at least 95% of the lines on
   the reference's real-time path.
2. G2 checks that the stub fails the test and that the test fails at least 80% of the compiling mutants of the
   reference (`datagen/mutate.py`).
3. G3 asks the model for variants of the passing reference that allocate or block. At least one must score as
   intended.

The test does not compute its own expected values. It passes each result to `rtk::trace`. The values the first
reference produces become the expected values of every other build. A failed gate goes back to the model with the
verifier's report, up to a set number of repairs. (Every label comes from the verifier instead of the LLM!!)

Every request goes through `datagen/budget.py`. It writes each response's tokens and price to a ledger file and
stops before the total could pass the spending stop. The endpoint goes in `OPENAI_BASE_URL` and `OPENAI_API_KEY`.
The deployment names go in `K3_1_MODEL_NAME` and `DSV4_1_MODEL_NAME`. Pass them with `docker run --env-file`.

```bash
python -m competition.rtsafe.datagen.generate selftest --work <folder outside /tmp>
python -m competition.rtsafe.datagen.generate run --out <dir> --ledger <ledger.jsonl> --per-model 20 \
  --stop-at-usd 6 --authors kimi --workers 3
python -m competition.rtsafe.datagen.generate report --out <dir> --ledger <ledger.jsonl>
```

`selftest` runs the gates on a hand-written task in `datagen/fixtures/` and sends no request to a model. A rerun
with the same `--out` reuses the saved answers and sends only the missing requests. Our Kimi deployment allows
50,000 tokens per minute, so the example uses three workers.

### Inject allocations and hazards

```bash
python -m competition.rtsafe.injector.build_ladder --kernels <kernel dir> --malloc-guard /opt/malloc_guard \
  --out <dir>
```

The injector builds tasks in rungs of rising difficulty:

| Rung | What it adds |
|---|---|
| `hidden_1` | one allocation on every cycle, hidden behind a getter, a parameter type or a log message |
| `rare_1` | one allocation that happens on some cycles only |
| `multi_2`, `multi_3` | two or three allocation sites, at least one of three rare |
| `sized_1`, `sized_3` | `hidden_1` and `multi_3` in a longer file with unused classes of the same domain |
| `hazard_1` | one lock, blocking call or rare print, with no allocation |

## Check the verifier

After any change to the scorer, its headers or `librtplus`, score RT-SWE-Bench's kernels again in the scorer image
and compare with the verdicts stored when they were generated:

```bash
python -m competition.rtsafe.scorer.check_stored_verdicts --kernels <rt-swe-bench>/synthetic/dataset/kernels \
  --malloc-guard /opt/malloc_guard --out <results.jsonl>
```

It exits with status 1 when any verdict differs. On 10 December 2026 all 521 stored verdicts matched, in an image
built from `scorer/Dockerfile` too.

## Agent baselines

The agent baselines of the base models use RT-SWE-Bench's own agent harness with the scorer image, so they stay
comparable with its paper. Run the harness from the RT-SWE-Bench checkout against a model server:

```bash
IMAGE=rtsafe-scorer:halo-1.3.1 GEN_BACKEND=docker python3 scripts/agent_synthetic.py run \
  --cands synthetic/dataset/kernels --model <served name> --base-url "$VLLM_SERVER_URL" \
  --conditions C0,C1,C2 --samples 3 --workers 64 --out <runs dir>
```

Then, from the Halo repository root, `eval/baseline_table.py` prints the outcome shares with 95% intervals. It
draws the bootstrap over kernels, because the tasks of one kernel share its code and test:

```bash
python3 -m competition.rtsafe.eval.baseline_table --runs <runs dir> --compare <model A>=<model B>
```

## Train

[TODO: the training recipe and command.] 

## What it builds on

- RT-SWE-Bench (Apache-2.0), our own earlier benchmark and paper: the task layout, the kernels, the agent
  harness.
- malloc-guard by Intrinsic (Apache-2.0), built from source at commit `cb7c4459`.
- libclang 18.1.1 from PyPI.
