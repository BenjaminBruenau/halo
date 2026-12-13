#!/usr/bin/env bash
# Score one patch on one real-code task of Sophus or the ROS libraries inside Halo's trainer image, after
# scripts/prepare_workspaces.sh. Same interface and verdict as scripts/evaluate.sh, with a bwrap sandbox and an own copy
# of the library's built workspace in place of a container, so eval/repo_files_score.py can run many at once.
#   LOG_DIR=<log dir> bash competition/rtsafe/realcode/scripts/evaluate_in_image.sh <task dir> <patch.diff | none>
# bwrap needs SYS_ADMIN and NET_ADMIN on the container.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
TASK=$(realpath "$1")
PATCH=$2
LOG=$(realpath -m "${LOG_DIR:?set LOG_DIR to the folder for the logs}")
mkdir -p "$LOG"
PATCH_IN=none
if [[ "$PATCH" != none ]]; then
  PATCH_IN="$LOG/patch_scored.diff"
  python3 "$HERE/scripts/scorable_patch.py" "$PATCH" "$PATCH_IN" "$LOG/dropped_test_files.txt"
fi
# The ROS libraries are the target of realcode/ itself, the others have a folder under targets/.
TARGET=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("target", "."))' "$TASK/task.json")
WORKSPACE=/workspaces/$([[ "$TARGET" == . ]] && echo ros || basename "$TARGET")
PROBES="$HERE/$TARGET/probes"
[[ -d "$TASK/probes" ]] && PROBES="$TASK/probes"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cp -a "$WORKSPACE" "$WORK/ws"
bwrap --ro-bind / / --dev /dev --tmpfs /tmp --bind "$WORK/ws" /ws --ro-bind "$PROBES" /ws/src/rtsafe_realcode_probes \
  --ro-bind "$TASK" "$TASK" --bind "$LOG" "$LOG" --setenv TMPDIR /tmp --setenv HOME /tmp \
  --setenv MALLOC_GUARD /opt/malloc_guard --unshare-all --die-with-parent --new-session --cap-drop ALL -- \
  bash -c 'source /ws/env.sh && exec bash "$@"' score "$HERE/score_task.sh" "$TASK" "$PATCH_IN" "$LOG" \
  > "$LOG/sandbox.log" 2>&1
python3 -c 'import json, sys; r = json.load(open(sys.argv[1])); r["logs"] = sys.argv[2]; print(json.dumps(r))' \
  "$LOG/result.json" "$LOG"
