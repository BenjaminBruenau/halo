#!/usr/bin/env bash
# The judged eval, one command in Halo's trainer image against a model server at $VLLM_SERVER_URL. Three parts, the main
# one first:
#   agent:   the model works in real C++ libraries (Sophus and three ROS 2 control libraries) as an engineer would: it
#            searches, reads, edits, builds and runs the library's own tests. Features to add, functions to write, bugs to
#            fix, allocations and locks to remove. It counts if hidden tests pass and the real-time calls stay free of
#            allocations, locks, waits and output
#   real:    single answers to more tasks in the same libraries, judged the same way
#   kernels: single answers on small real-time classes, with rt_safe_resolved and rt_safe_resolved_plus
# Run from the repository root as root, once per seed:
#   bash competition/rtsafe/eval/judged_eval.sh <served model name> <seed> <data dir> <output dir>
# <data dir> holds agent/tasks/, real/tasks.jsonl, real/tasks/ and kernels/. Results: summary.json in
# <output dir>/seed_<seed>/{agent,real,kernels}/.
# The agent thinks and calls tools, the single answers are without thinking: the server needs Gemma 4's parsers
# (--reasoning-parser gemma4 --enable-auto-tool-choice --tool-call-parser gemma4) and a window of 131,072 tokens.
# First the script installs what the image lacks (the libclang library for the kernels' static check, malloc-guard with
# our hooks, colcon, Sophus, ROS 2 Jazzy and the ROS libraries of the tasks), which takes about three minutes. If ROS's
# package server does not answer, the script says so and leaves the ROS tasks out. summary.json has a line per
# repository, so two models are compared on the same parts. Model-written code runs in bwrap sandboxes, which need
# SYS_ADMIN and NET_ADMIN on the container. SESSIONS sets how many agent sessions run at once (default 16).
set -euo pipefail
MODEL=$1
SEED=$2
DATA=$(realpath "$3")
OUT=$(realpath -m "$4")/seed_$SEED
REALCODE=competition/rtsafe/realcode/scripts
mkdir -p "$OUT/agent" "$OUT/real" "$OUT/kernels"
# The free memory decides how much is built at once. The container's own limit counts too, if it has one.
GB_FREE=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
LIMIT=$(cat /sys/fs/cgroup/memory.max)
[[ $LIMIT == max ]] || GB_FREE=$(( LIMIT >> 30 < GB_FREE ? LIMIT >> 30 : GB_FREE ))
at_most() { echo $(( $1 < $2 ? ($1 > 0 ? $1 : 1) : $2 )); }
# One answer rebuilds up to four of Sophus's tests at once, and the largest take 4.5 GB each to compile.
# A run needs about 280 such builds, so this number decides how long it takes. BUILDS in the environment sets it by hand:
# most builds stay under 10 GB.
BUILDS=${BUILDS:-$(at_most $(( GB_FREE / 18 )) $(( ($(nproc) + 1) / 2 )))}
# The preparation builds up to four ROS packages at once, with this many compilers each.
CMAKE_BUILD_PARALLEL_LEVEL=$(at_most $(( GB_FREE / 6 )) "$(nproc)")
export CMAKE_BUILD_PARALLEL_LEVEL

# The single answers need only the server, which is idle while the libraries are prepared.
python -m competition.rtsafe.eval.repo_files_ask --tasks "$DATA/real/tasks.jsonl" --model "$MODEL" --format edits \
  --conditions C0 --seeds "$SEED" --workers 32 --out "$OUT/real" > "$OUT/real/ask.log" 2>&1 &
ASK=$!
pip install --quiet --no-cache-dir libclang==18.1.1
bash "$REALCODE/prepare_workspaces.sh" sophus > "$OUT/prepare_sophus.log" 2>&1
TASKS=''  # a pattern of task ids, all of them
if ! timeout 1200 bash "$REALCODE/prepare_workspaces.sh" ros > "$OUT/prepare_ros.log" 2>&1; then
  TASKS='(?i)^sophus'
  echo "ROS could not be installed (see $OUT/prepare_ros.log): the results hold Sophus and the kernels only" >&2
fi
python -m competition.rtsafe.realcode.agent --benchmark "$DATA/agent" --model "$MODEL" --seeds "$SEED" --check tests \
  --tools fixed --thinking --match "$TASKS" --workers "${SESSIONS:-16}" --jobs "$BUILDS" --out "$OUT/agent"
wait "$ASK"
# Scoring the single answers is work for the processor, asking for the kernels mostly for the server, so they run at once.
python -m competition.rtsafe.eval.repo_files_score --benchmark "$DATA/real" --scorer "$REALCODE/evaluate_in_image.sh" \
  --match "$TASKS" --jobs "$BUILDS" --out "$OUT/real" > "$OUT/real/score.log" 2>&1 &
SCORE=$!
python -m competition.rtsafe.eval.kernel_eval --model "$MODEL" --seed "$SEED" --tasks "$DATA/kernels" \
  --malloc-guard /opt/malloc_guard --out "$OUT/kernels"
wait "$SCORE"
