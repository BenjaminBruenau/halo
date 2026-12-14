#!/usr/bin/env bash
# The training set of the 31B in one command, from what the untouched 31B wrote: solved agent sessions, right answers to
# measured questions, exact edits and general answers against forgetting. CPU only, in the scorer image.
#   bash competition/rtsafe/train/build_rows.sh <data folder> <output folder>
# The data folder holds
#   leave-out.txt                                the ids of all tasks that are for testing only
#   sessions/<kind>/<task>/session_<seed>.json   agent sessions (realcode/agent.py), see below for the kinds
#   questions/<name>.jsonl, answers/<name>.jsonl measured questions and the model's answers (realcode/graded_answers.py)
#   edits.jsonl                                  answers to the practice edits (realcode/edit_practice.py)
#   rows/<name>.jsonl                            finished rows of the other builders in this folder
#   replay/<name>.jsonl                          general rows (replay_rows.py)
# The kind of a session says which texts of private_words/ it was held with. No row holds these texts.
# Optional: PER_TASK (sessions of one task and kind, default 3), QUESTIONS (rows per file of questions, default 80),
# EDITS (default 50), ROWS (rows per file of rows/, default 40), REPLAY_SHARE (of all rows, default 0.3),
# LIBRARY_SHARE (most trained text from one library, default 0.25).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
DATA=$(realpath "$1"); OUT=$(realpath -m "$2"); mkdir -p "$OUT"
WORDS=/workspace/competition/rtsafe/train/private_words
declare -A HELP=(
  [plain]=""
  [start]="--advice $WORDS/start.txt"
  [tests]="--coach $WORDS/tests_pass.txt"
  [both]="--advice $WORDS/start.txt --coach $WORDS/tests_pass.txt"
  [early]="--advice $WORDS/start.txt --coach $WORDS/tests_pass.txt --early $WORDS/early.txt"
  [again]="--advice $WORDS/start.txt --coach $WORDS/tests_pass_search.txt --early $WORDS/early_all_folders.txt"
)

run() {
  docker run --rm --network none -u "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -w /workspace --entrypoint python \
    --mount type=bind,src="$REPO",dst=/workspace,readonly --mount type=bind,src="$DATA",dst=/data,readonly \
    --mount type=bind,src="$OUT",dst=/out rtsafe-scorer:halo-1.3.1 -m "competition.rtsafe.$@"
}

TASK=() REPLAY=()
for dir in "$DATA"/sessions/*/; do
  kind=$(basename "$dir")
  # shellcheck disable=SC2086  # the options of a kind are several words
  run train.session_rows --own ${HELP[$kind]} --leave-out /data/leave-out.txt --per-task "${PER_TASK:-3}" \
    --max-row-chars 110000 --sessions "/data/sessions/$kind" --out "/out/sessions-$kind.jsonl"
  TASK+=(--task "/out/sessions-$kind.jsonl")
done
for file in "$DATA"/answers/*.jsonl; do
  name=$(basename "$file" .jsonl)
  run realcode.graded_answers rows --questions "/data/questions/$name.jsonl" --answers "/data/answers/$name.jsonl" \
    --out "/out/$name.jsonl"
  TASK+=(--task "/out/$name.jsonl:${QUESTIONS:-80}")
done
run realcode.edit_practice rows --answers /data/edits.jsonl --out /out/edits.jsonl
TASK+=(--task "/out/edits.jsonl:${EDITS:-50}")
for file in "$DATA"/rows/*.jsonl; do TASK+=(--task "/data/rows/$(basename "$file"):${ROWS:-40}"); done
for file in "$DATA"/replay/*.jsonl; do REPLAY+=(--replay "/data/replay/$(basename "$file")"); done
run train.mix_rows "${TASK[@]}" "${REPLAY[@]}" --replay-share "${REPLAY_SHARE:-0.3}" \
  --most-per-library "${LIBRARY_SHARE:-0.25}" --out /out/mix.jsonl
