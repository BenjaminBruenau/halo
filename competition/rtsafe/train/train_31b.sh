#!/usr/bin/env bash
# The whole training of our Gemma 4 31B adapter in one command, on one machine with two B200s (180 GB each), in Halo's
# trainer image, from the repository root. It runs the same steps and settings as train/modal_sft.py, which we used on
# rented cards: SFT from the untouched model, offline GRPO from the SFT model, one adapter out of both.
#   bash competition/rtsafe/train/train_31b.sh <rows folder> <output folder>
# The rows folder holds sft.jsonl and grpo.jsonl. The result is <output folder>/adapter, a LoRA of rank 128 for
# google/gemma-4-31B-it. SFT takes 38 minutes and GRPO 65, beside that the download of the model (63 GB) and the merge. The
# output folder needs 300 GB, because it holds three copies of the model. Finished steps are skipped in a second start, and
# a training that was cut off goes on from its newest checkpoint.
set -euo pipefail
ROWS=$(realpath "$1")
OUT=$(realpath -m "$2")
CONFIGS=competition/rtsafe/configs
export HALO_IN_CONTAINER=1 PYTHONPATH="$PWD" CUDA_DEVICE_MAX_CONNECTIONS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT"

# make <folder> <command>...: the command writes the folder given as its last argument, which gets its name when it is whole.
make() {
  local folder=$1
  shift
  [[ ! -d $folder ]] || return 0
  rm -rf "$folder.part"
  "$@" "$folder.part"
  mv "$folder.part" "$folder"
}
newest() { find "$1" -maxdepth 1 -name 'checkpoint-*' | sort -V | tail -1; }
# train <method> <config> <rows name in the config> <rows> <weights> <output folder> <option>...
train() {
  local method=$1 config=$2 name=$3 rows=$4 weights=$5 run=$6 resume=()
  shift 6
  [[ ! -e $run/done ]] || return 0
  mkdir -p "$run"
  if [[ -n $(newest "$run") ]]; then
    resume=(--resume_from_checkpoint=true)
  else
    rm -rf "$run" # left by a start that was cut off before its first checkpoint, Halo only trains into an empty folder
  fi
  grep -qx -- "- $name" "$CONFIGS/$config"
  sed "s#^- $name\$#- $rows#" "$CONFIGS/$config" > "$run.yaml"
  halo launch "$method" "$run.yaml" --nproc 2 -a launcher-configs/accelerate/multigpu_dp_config.yaml -- \
    --model_name_or_path="$weights" --output_dir="$run" --gradient_accumulation_steps=4 --save_strategy=steps \
    --save_only_model=false "$@" "${resume[@]}"
  touch "$run/done"
}

make "$OUT/model" hf download google/gemma-4-31B-it --local-dir
make "$OUT/text" python -m competition.rtsafe.train.text_tower --input_dir "$OUT/model" --output_dir
train sft sft-gemma4-31b-rtsafe-lora.yaml sft-train.jsonl "$ROWS/sft.jsonl" "$OUT/text" "$OUT/sft" \
  --num_train_epochs=2 --max_length=40960 --save_steps=10 --save_total_limit=20 --eval_strategy=no
make "$OUT/sft-merged" python scripts/after_training/merge_peft_adapters.py --streaming \
  --adapter_dir "$(newest "$OUT/sft")" --output_dir
train grpo/offline offline-grpo-gemma4-31b-rtsafe-lora.yaml grpo-train.jsonl "$ROWS/grpo.jsonl" "$OUT/sft-merged" "$OUT/grpo" \
  --num_train_epochs=3 --max_completion_length=49152 --save_steps=5 --save_total_limit=10
make "$OUT/adapter" python -m competition.rtsafe.train.join_adapters --adapters "$(newest "$OUT/sft")" "$(newest "$OUT/grpo")" --out
echo "the adapter is in $OUT/adapter"
