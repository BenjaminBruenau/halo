#!/usr/bin/env bash
# Run the kernel eval (kernel_eval.py) once per seed in the scorer image (scorer/Dockerfile) against the model server
# at $VLLM_SERVER_URL. Every answer is scored under bwrap, which needs the capabilities below on Docker.
#   bash competition/rtsafe/eval/run_kernel_eval.sh <served model name> <condition C0|C1> <task dir> <output dir> \
#     <seed>...
# Optional: KINDS (default implement,remediate), WORKERS (tasks in flight, default 128, fewer for long prompts on a
# server with a small KV cache), REPAIR_ROUNDS (default 3, 0 for first answers only, which per-task pass rates use).
# Each seed writes summary.json, results.jsonl, answers/ and eval.log to
# <output dir>/seed_<seed>/. It runs from its own copy of competition/ in code/ beside them, so edits made while it
# runs do not reach it (bash rereads score_kernel.sh and g++ the headers for every answer).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
MODEL=$1; COND=$2; TASKS=$(realpath "$3"); OUT_ROOT=$(realpath -m "$4"); shift 4
KINDS=${KINDS:-implement,remediate}
WORKERS=${WORKERS:-128}
REPAIR_ROUNDS=${REPAIR_ROUNDS:-3}
for SEED in "$@"; do
  OUT="$OUT_ROOT/seed_$SEED"
  mkdir -p "$OUT"
  rm -rf "$OUT/code" && mkdir "$OUT/code" && cp -r "$REPO/competition" "$OUT/code/"
  docker run --rm --network host --cap-add SYS_ADMIN --cap-add NET_ADMIN \
    --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
    -e PYTHONDONTWRITEBYTECODE=1 -e VLLM_SERVER_URL="$VLLM_SERVER_URL" -e HOST_IDS="$(id -u):$(id -g)" \
    --mount type=bind,src="$OUT/code",dst=/workspace,readonly \
    --mount type=bind,src="$TASKS",dst=/kernels,readonly \
    --mount type=bind,src="$OUT",dst=/out \
    -w /workspace rtsafe-scorer:halo-1.3.1 \
    bash -c "python -m competition.rtsafe.eval.kernel_eval --model '$MODEL' --seed $SEED --condition $COND \
               --kinds $KINDS --tasks /kernels --malloc-guard /opt/malloc_guard --out /out --workers $WORKERS \
               --repair-rounds $REPAIR_ROUNDS; \
             status=\$?; chown -R \"\$HOST_IDS\" /out; exit \$status" > "$OUT/eval.log" 2>&1
done
