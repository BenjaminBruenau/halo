#!/usr/bin/env bash
# Serve a local model folder with Halo's vLLM image, run one command against it, then stop the server.
#   bash competition/rtsafe/eval/vllm_serve.sh <model dir> <served name> <tensor parallel size> <max model len> \
#     <command> [args...]
# The command sees VLLM_SERVER_URL, the server's OpenAI API root. Optional: GPUS (device list such as 0,2, default
# all), PORT (default 8000), SERVER_LOG (file that gets the server's log when it stops), SERVER_ARGS (more vLLM
# options, such as "--reasoning-parser gemma4", and a later option wins over the ones set here), ADAPTERS (LoRA adapters
# to serve beside the model on the same server, each as <served name>=<folder>, separated by spaces), DOCKER_ARGS (more
# options for the server's container, such as a mount).
set -u
MODEL=$1; NAME=$2; TP=$3; LEN=$4; shift 4
GPUS=${GPUS:-all}
PORT=${PORT:-8000}
SERVER="vllm-$PORT-$$"
if [ "$GPUS" = all ]; then DEVICES=all; else DEVICES="\"device=$GPUS\""; fi
ADAPTER_ARGS=(); MOUNTS=()
for adapter in ${ADAPTERS:-}; do
  MOUNTS+=(-v "${adapter#*=}:${adapter#*=}:ro")
done
if [ -n "${ADAPTERS:-}" ]; then
  RANK=$(for adapter in $ADAPTERS; do sed -n 's/^ *"r": \([0-9]*\),*$/\1/p' "${adapter#*=}/adapter_config.json"; done | sort -n | tail -1)
  # shellcheck disable=SC2206  # one word per adapter
  ADAPTER_ARGS=(--enable-lora --max-lora-rank "${RANK:?an adapter names no rank}" --lora-modules $ADAPTERS)
fi
trap 'docker stop "$SERVER" > /dev/null 2>&1; if [ -n "${SERVER_LOG:-}" ]; then docker logs "$SERVER" > "$SERVER_LOG" 2>&1; fi; docker rm "$SERVER" > /dev/null 2>&1' EXIT
docker run -d --name "$SERVER" --gpus "$DEVICES" --ipc=host --network host \
  -e HF_HUB_OFFLINE=1 -v "${MODEL}:${MODEL}:ro" "${MOUNTS[@]}" ${DOCKER_ARGS:-} halo:vllm-0.32.0 \
  "${MODEL}" --served-model-name "$NAME" --port "$PORT" --tensor-parallel-size "$TP" --max-model-len "$LEN" \
  --gpu-memory-utilization 0.90 --enable-prefix-caching ${SERVER_ARGS:-} "${ADAPTER_ARGS[@]}" > /dev/null
until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
  [ "$(docker inspect -f '{{.State.Running}}' "$SERVER")" = true ] || { docker logs --tail 40 "$SERVER" 2>&1; echo "server exited before it became ready"; exit 1; }
  sleep 5
done
export VLLM_SERVER_URL="http://127.0.0.1:$PORT/v1"
"$@"
