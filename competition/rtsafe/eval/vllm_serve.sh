#!/usr/bin/env bash
# Serve a local model folder with Halo's vLLM image, run one command against it, then stop the server.
#   bash competition/rtsafe/eval/vllm_serve.sh <model dir> <served name> <tensor parallel size> <max model len> \
#     <command> [args...]
# The command sees VLLM_SERVER_URL, the server's OpenAI API root. Optional: GPUS (device list such as 0,2, default
# all), PORT (default 8000), SERVER_LOG (file that gets the server's log when it stops), SERVER_ARGS (more vLLM
# options, such as "--reasoning-parser gemma4", and a later option wins over the ones set here).
set -u
MODEL=$1; NAME=$2; TP=$3; LEN=$4; shift 4
GPUS=${GPUS:-all}
PORT=${PORT:-8000}
SERVER="vllm-$PORT-$$"
if [ "$GPUS" = all ]; then DEVICES=all; else DEVICES="\"device=$GPUS\""; fi
trap 'if [ -n "${SERVER_LOG:-}" ]; then docker logs "$SERVER" > "$SERVER_LOG" 2>&1; fi; docker stop "$SERVER" > /dev/null 2>&1' EXIT
docker run -d --rm --name "$SERVER" --gpus "$DEVICES" --ipc=host --network host \
  -e HF_HUB_OFFLINE=1 -v "${MODEL}:${MODEL}:ro" halo:vllm-0.32.0 \
  "${MODEL}" --served-model-name "$NAME" --port "$PORT" --tensor-parallel-size "$TP" --max-model-len "$LEN" \
  --gpu-memory-utilization 0.90 --enable-prefix-caching ${SERVER_ARGS:-} > /dev/null
until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
  docker inspect "$SERVER" > /dev/null 2>&1 || { echo "server exited before it became ready"; exit 1; }
  sleep 5
done
export VLLM_SERVER_URL="http://127.0.0.1:$PORT/v1"
"$@"
