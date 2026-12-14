#!/usr/bin/env bash
# A part of our eval in one command. The eval is RT-SWE-Bench for agents: 162 tasks in ten real C++ libraries. The model
# works as an engineer would: it searches, reads, edits, builds and runs the library's own tests. A task is solved if hidden
# tests pass and the real-time calls stay free of allocations, locks, waits and output.
#
# Which part, and why not all 162:
#   45 tasks   the default: the hard and super hard tasks of the four libraries that Halo's trainer image can build (Sophus
#              and three ROS 2 control libraries). The whole benchmark has 74 tasks of these levels.
#   121 tasks  LEVELS=all: the easy and medium tasks of these libraries too. It may take longer than two hours.
#   41 tasks   never here: their libraries need Docker images of their own (README.md, Run the whole benchmark).
# So compare the result with our results on the same tasks and not with our number for all 162. The script prints both side
# by side at its end (eval/our_results.py), and eval/our_results.csv holds our result for every task and seed.
#
# Run from the repository root as root, once per seed:
#   bash competition/rtsafe/eval/judged_eval.sh <served model name> <seed> <benchmark folder> <output dir>
# <benchmark folder> holds tasks/<id>/. Results in <output dir>/seed_<seed>/: summary.json, beside_our_results.md and one
# session per task.
# The server needs Gemma 4's parsers (--reasoning-parser gemma4 --enable-auto-tool-choice --tool-call-parser gemma4) and a
# window of 131,072 tokens.
# First the script installs what the image lacks (malloc-guard with our hooks, colcon, Sophus, ROS 2 Jazzy and the ROS
# libraries of the tasks), which takes about three minutes. Model-written code runs in bwrap sandboxes, which need SYS_ADMIN
# and NET_ADMIN on the container. A run that was cut off goes on with the same command.
# SESSIONS sets how many sessions run at once, BUILDS how many builds.
set -euo pipefail
MODEL=$1
SEED=$2
BENCHMARK=$(realpath "$3")
OUT=$(realpath -m "$4")/seed_$SEED
REALCODE=competition/rtsafe/realcode/scripts
mkdir -p "$OUT"
# The sandboxes for model-written code run without root's special rights, so they enter only folders that are open to all.
chmod a+rx "$4" "$OUT"
for folder in "$PWD" "$BENCHMARK/tasks" "$OUT"; do
  setpriv --bounding-set=-all ls "$folder" > /dev/null \
    || { echo "The sandboxes cannot read $folder. Open it and the folders above it with chmod a+rx." >&2; exit 1; }
done
# The free memory decides how much is built at once. The container's own limit counts too, if it has one.
GB_FREE=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
LIMIT=$(cat /sys/fs/cgroup/memory.max)
[[ $LIMIT == max ]] || GB_FREE=$(( LIMIT >> 30 < GB_FREE ? LIMIT >> 30 : GB_FREE ))
at_most() { echo $(( $1 < $2 ? ($1 > 0 ? $1 : 1) : $2 )); }
# One patch rebuilds up to four of Sophus's tests at once, and the largest take 4.5 GB each to compile. Most builds stay
# under 10 GB.
BUILDS=${BUILDS:-$(at_most $(( GB_FREE / 18 )) $(( ($(nproc) + 1) / 2 )))}
# The preparation builds up to four ROS packages at once, with this many compilers each.
CMAKE_BUILD_PARALLEL_LEVEL=$(at_most $(( GB_FREE / 6 )) "$(nproc)")
export CMAKE_BUILD_PARALLEL_LEVEL

python - "$BENCHMARK" "${LEVELS:-hard,super hard}" "$OUT" <<'EOF'
import json
import sys
from pathlib import Path

benchmark, levels, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
tasks = [json.loads(p.read_text()) for p in sorted(benchmark.glob("tasks/*/task.json"))]
chosen = [t for t in tasks if t["repo"] in ("sophus", "control_toolbox", "kinematics_interface", "ur_driver")
          and (levels == "all" or t["part"] in levels.split(","))]
(out / "tasks.txt").write_text("".join(f"{t['id']}\n" for t in chosen))
(out / "long_tasks.txt").write_text("".join(f"{t['id']}\n" for t in chosen if t["part"] == "super hard"))
print(f"{len(chosen)} of the {len(tasks)} tasks in {benchmark}")
EOF
for family in sophus ros; do
  timeout 1200 bash "$REALCODE/prepare_workspaces.sh" $family > "$OUT/prepare_$family.log" 2>&1 \
    || { echo "The libraries could not be installed, see $OUT/prepare_$family.log" >&2; exit 1; }
done
python -m competition.rtsafe.realcode.agent --benchmark "$BENCHMARK" --tasks-file "$OUT/tasks.txt" \
  --long-tasks "$OUT/long_tasks.txt" --model "$MODEL" --seeds "$SEED" --check tests --tools fixed --thinking \
  --role "You are a coding agent in a sandbox." --workers "${SESSIONS:-14}" --jobs "$BUILDS" --out "$OUT"
python -m competition.rtsafe.eval.our_results "$OUT" | tee "$OUT/beside_our_results.md"
