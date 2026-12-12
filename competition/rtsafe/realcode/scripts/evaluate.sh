#!/usr/bin/env bash
# Score one patch on one mined real-code task (tasks/<id>/task.json) in a fresh container of the task's image, with
# the interface of RT-SWE-Bench's scripts/evaluate.sh, so eval/repo_files_score.py drives both. The task's target
# (a folder under competition/rtsafe/realcode, see census.sh, default the folder itself) gives the probes.
#   LOG_DIR=<log dir> bash competition/rtsafe/realcode/scripts/evaluate.sh <task dir> <patch.diff | none>
# Prints one JSON line: {"task", "applied", "build", "F", "R", "tests", "probes", "logs"}.
# F: the task's tests pass. R: none of the task's probes saw an allocation in its guarded cycles.
# Edits to test files are dropped before scoring, as in SWE-bench: a patch must not pass by changing the tests.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
TASK=$(realpath "$1")
PATCH=$2
LOG=$(realpath -m "${LOG_DIR:?set LOG_DIR to the folder for the logs}")
read -r IMAGE TARGET < <(python3 -c 'import json, sys; t = json.load(open(sys.argv[1]))
print(t["image"], t.get("target", "."))' "$TASK/task.json")
mkdir -p "$LOG"
PATCH_IN=none
if [[ "$PATCH" != none ]]; then
  python3 - "$PATCH" "$LOG/patch_scored.diff" "$LOG/dropped_test_files.txt" <<'EOF'
import re
import sys

src, dst, dropped = sys.argv[1:4]
blocks = re.split(r"(?m)^(?=diff --git )", open(src, errors="replace").read())
test_file = re.compile(r"(^|/)tests?/")
keep, drop = [], []
for block in blocks:
    m = re.match(r"diff --git a/(\S+)", block)
    if m and test_file.search(m.group(1)):
        drop.append(m.group(1))
    else:
        keep.append(block)
open(dst, "w").write("".join(keep))
open(dropped, "w").write("\n".join(drop))
EOF
  PATCH_IN=/log/patch_scored.diff
fi
# A target whose library is header-only and has many test programs holds an empty file build_named_tests: then only the
# tests a task names are built.
NAMED=0
[[ -f "$HERE/$TARGET/build_named_tests" ]] && NAMED=1
# No network: parallel containers would otherwise discover each other's ROS 2 nodes in the package tests.
docker run --rm --network none -e BUILD_NAMED_TESTS=$NAMED \
  -v "$HERE/$TARGET/probes:/ws/src/rtsafe_realcode_probes:ro" -v "$HERE/../scorer:/rtsafe/scorer:ro" \
  -v "$HERE/score_task.sh:/rtsafe/score_task.sh:ro" \
  -v "$TASK:/task:ro" -v "$LOG:/log" "$IMAGE" \
  bash -c "bash /rtsafe/score_task.sh /task $PATCH_IN /log; status=\$?; chown -R $(id -u):$(id -g) /log; exit \$status" \
  > "$LOG/container.log" 2>&1
python3 -c 'import json, sys; r = json.load(open(sys.argv[1])); r["logs"] = sys.argv[2]; print(json.dumps(r))' \
  "$LOG/result.json" "$LOG"
