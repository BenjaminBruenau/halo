#!/usr/bin/env bash
# The judged eval (D14, D59): the kernel tier eval (kernel_eval.py) in Halo's trainer image, against a model server at
# $VLLM_SERVER_URL. It reports F, R and R+ (rt_safe_resolved is the headline, rt_safe_resolved_plus next to it).
# Run from the repository root, once per seed:
#   bash competition/rtsafe/eval/judged_eval.sh <served model name> <seed> <task dir> <output dir>
# Before the eval it installs what the image lacks: the libclang C library for the static half of R+ (a pinned pip
# install, which the organizers' FAQ counts as a patched image) and malloc-guard with our R+ hooks, built from source
# into <output dir>/malloc_guard (git and cmake are in the image). A second seed with the same output dir reuses that
# build. Model-written code runs in a bwrap sandbox, which needs SYS_ADMIN and NET_ADMIN on the container.
set -euo pipefail
MODEL=$1
SEED=$2
TASKS=$3
OUT=$4
GUARD="$OUT/malloc_guard"
pip install --quiet --no-cache-dir libclang==18.1.1
if [ ! -f "$GUARD/lib/librtplus.so" ]; then
  bash competition/rtsafe/scorer/build_malloc_guard.sh "$GUARD"
fi
python -m competition.rtsafe.eval.kernel_eval --model "$MODEL" --seed "$SEED" --tasks "$TASKS" \
  --malloc-guard "$GUARD" --out "$OUT/seed_$SEED"
