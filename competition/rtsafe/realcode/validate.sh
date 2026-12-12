#!/usr/bin/env bash
# Validate mined real-code tasks as RT-SWE-Bench's verify.sh does: the unpatched code must pass the tests and fail R
# (F=1, R=0), the reference patch must pass both (F=1, R=1). A task of kind harden (task.json) locks, waits or does
# I/O without allocating: unpatched F=1, R=1, R+=0, reference F=1, R+=1. A task of kind partial has a function body
# emptied by its base patch: unpatched it builds and fails a test (F=0), the reference passes F, R and R+. A task of
# kind history (issue_tasks.py) is valid when the reference passes F, R and R+ and the unpatched code fails one of
# them; issue_tasks.py finish then names it bugfix or feature (unpatched F=0, its start state may not build, since the
# kept tests may call what the change added), remediate or harden. A bugfix task made by bug_tasks.py (origin
# mutation) must also build unpatched. Writes the two verdicts to <task>/validation.jsonl
# and prints one line per task. A verdict already in <log dir> is kept, so a run started again on the same log dir
# scores only what is missing.
#   bash competition/rtsafe/realcode/validate.sh <log dir> <task dir>...
# Optional: JOBS (scorer containers at once, default 3).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
LOG=$(realpath -m "$1")
shift
JOBS=${JOBS:-3}
mkdir -p "$LOG"
for task in "$@"; do
  t=$(realpath "$task")
  printf '%s none\n%s reference\n' "$t" "$t"
done | xargs -P "$JOBS" -L 1 bash -c '
  t=$0; which=$1; id=$(basename "$t")
  [[ -f "'"$LOG"'/$id-$which/result.json" ]] && exit 0
  patch=none; [[ $which == reference ]] && patch="$t/reference.diff"
  LOG_DIR="'"$LOG"'/$id-$which" bash "'"$HERE"'/scripts/evaluate.sh" "$t" "$patch" > /dev/null'
for task in "$@"; do
  t=$(realpath "$task")
  id=$(basename "$t")
  python3 - "$LOG/$id-none/result.json" "$LOG/$id-reference/result.json" "$t/validation.jsonl" "$t/task.json" <<'EOF'
import json
import sys

none, reference = (json.loads(open(p).read()) for p in sys.argv[1:3])
task = json.loads(open(sys.argv[4]).read())
kind = task.get("kind")
with open(sys.argv[3], "w") as f:
    for name, r in (("none", none), ("reference", reference)):
        f.write(json.dumps({"patch": name, "F": r["F"], "R": r["R"], "Rplus": r["Rplus"], "tests": r["tests"]}) + "\n")
if kind == "partial":
    valid = none["build"] == 1 and none["F"] == 0 and reference["F"] == 1 and reference["R"] == 1 and reference["Rplus"] == 1
elif kind in ("bugfix", "feature"):
    # A mutant must build: a compiler error would point at the bug.
    valid = none["F"] == 0 and reference["F"] == 1 and reference["R"] == 1 and reference["Rplus"] == 1 and (
        task.get("origin") != "mutation" or none["build"] == 1)
elif kind == "history":
    # issue_tasks.py finish names the kind from the two verdicts
    valid = reference["F"] == 1 and reference["R"] == 1 and reference["Rplus"] == 1 and (
        none["F"] == 0 or none["R"] == 0 or none["Rplus"] == 0)
elif kind == "harden":
    valid = none["F"] == 1 and none["R"] == 1 and none["Rplus"] == 0 and reference["F"] == 1 and reference["Rplus"] == 1
else:
    valid = none["F"] == 1 and none["R"] == 0 and reference["F"] == 1 and reference["R"] == 1
print(f"{none['task']}: {'valid' if valid else 'INVALID'}  unpatched F={none['F']} R={none['R']} R+={none['Rplus']}  "
      f"reference F={reference['F']} R={reference['R']} R+={reference['Rplus']}  tests: {reference['tests'].strip()}")
EOF
done
