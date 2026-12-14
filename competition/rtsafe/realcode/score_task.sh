#!/usr/bin/env bash
# Inside the mining image (called by evaluate.sh): apply the task's base patch (optional, it makes the start state the
# model saw, as RT-SWE-Bench's base.diff does), then a patch, then the task's hidden tests (tests.diff, optional, like
# SWE-bench's test patch), rebuild the task's packages, run their tests (F) and the task's probes (R: no allocation in
# any guarded cycle, R+: R and no lock, wait, sleep, I/O or free either), and write <log dir>/result.json. A probe that
# stops early or reports a wrong result in a cycle is a failed test, so F is 0 then.
#   score_task.sh <task dir> <patch.diff | none> <log dir>
# task.json fields used here: id, repo (folder under /ws/src), base_patch (optional), rebuild (packages to build, in
# order), tests (pairs of package and ctest regex), probes (each a probe binary and its arguments, where @config@
# stands for the probes' config folder, as in census_probes.txt. Without probes R and R+ stay 0), guard (optional:
# "allocations" for a loop that locks or prints outside the task's code too, then R+ is null and R decides).
# BUILD_NAMED_TESTS=1: of the packages with tests in task.json, build only the libraries and those tests' programs. A
# header-only library with a hundred test programs otherwise compiles them all for every patch, to run a handful. With
# "libraries": false in task.json only those programs and what they link, for a package with hundreds of libraries.
# Four compilers at once and no load limit, so many patches can be scored side by side.
# No -u: the ROS setup scripts read unset variables.
set -o pipefail
TASK=$1
PATCH=$2
LOG=$3
CMAKE_ARGS=(-G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=ON)
field() { python3 -c 'import json, sys; t = json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' "$TASK/task.json" "$1"; }
ID=$(field 't["id"]')
REPO=/ws/src/$(field 't["repo"]')
BASE=$(field 't.get("base_patch", "")')
read -r -a REBUILD <<< "$(field '" ".join(t["rebuild"])')"
LIBRARIES=$(field 't.get("libraries", True)')
# The build outputs of a CMake package in its build folder $1 that the tests matching the regex $2 need.
named_targets() {
  python3 - "$1" "$2" "$LIBRARIES" <<'EOF'
import os, re, subprocess, sys
from pathlib import Path

build, regex, libraries = sys.argv[1:]
# From CMake's test files, because ctest names no program that is not built yet.
programs = {os.path.relpath(f.parent / program, build) for f in Path(build).rglob("CTestTestfile.cmake")
            for name, program in re.findall(r'^add_test\((?:\[=*\[)?(.+?)(?:\]=*\])? "([^"]+)"', f.read_text(), re.M)
            if re.search(regex, name)}
targets = subprocess.run(["ninja", "-t", "targets", "all"], cwd=build, capture_output=True, text=True, check=True).stdout
linked = [line.rsplit(": ", 1) for line in targets.splitlines() if "_LINKER__" in line]
print(*[out for out, rule in linked if (libraries == "True" and "_LIBRARY_LINKER__" in rule) or out in programs])
EOF
}
cd /ws
applied=1; build=1; F=0; R=0; Rplus=0; tests=""; probes="[]"
if [[ -n "$BASE" ]]; then
  git -C "$REPO" apply --whitespace=nowarn "$TASK/$BASE" > "$LOG/apply.log" 2>&1 || applied=0
fi
if [[ $applied == 1 && "$PATCH" != none ]]; then
  git -C "$REPO" apply --whitespace=nowarn "$PATCH" >> "$LOG/apply.log" 2>&1 || applied=0
fi
if [[ $applied == 1 && -f "$TASK/tests.diff" ]]; then
  git -C "$REPO" apply --whitespace=nowarn "$TASK/tests.diff" >> "$LOG/apply.log" 2>&1 || {
    # The patch and the tests change the same lines, of a CMakeLists.txt for example. The tests' version of that file
    # counts, so the patch's changes to the files of tests.diff go.
    mapfile -t files < <(git apply --numstat "$TASK/tests.diff" | cut -f3)
    { git -C "$REPO" apply -R --whitespace=nowarn "${files[@]/#/--include=}" "$PATCH" \
      && git -C "$REPO" apply --whitespace=nowarn "$TASK/tests.diff"; } >> "$LOG/apply.log" 2>&1 || applied=0
  }
fi
if [[ $applied == 1 && "${BUILD_NAMED_TESTS:-0}" == 1 ]]; then
  while read -r package regex; do
    # A patch that changes a CMakeLists.txt can add test programs.
    ninja -C "build/$package" build.ninja >> "$LOG/build.log" 2>&1 || build=0
    read -r -a targets <<< "$(named_targets "/ws/build/$package" "$regex")"
    { ninja -C "build/$package" -j 4 "${targets[@]}" && cmake --install "build/$package"; } >> "$LOG/build.log" 2>&1 || build=0
  done < <(field '"\n".join(f"{p} {r}" for p, r in t["tests"])')
elif [[ $applied == 1 ]]; then
  colcon build --packages-select "${REBUILD[@]}" --event-handlers console_cohesion+ --cmake-args "${CMAKE_ARGS[@]}" > "$LOG/build.log" 2>&1 || build=0
else
  build=0
fi
if [[ $build == 1 ]]; then
  source /ws/install/setup.bash
  F=1
  # A wrong answer can loop and take memory without end. Tests and probes fail at 32 GB each and the machine lives on.
  ulimit -v $((32 * 1024 * 1024))
  while read -r package regex; do
    # A test without its own time limit gets 300 seconds, so an answer that loops forever fails instead of hanging.
    # colcon itself can hang after such a test, hence the outer limit. A cut-off run leaves no results, which
    # test-result would report as 0 tests and no failure, so a cut-off run and a run of 0 tests both fail F.
    # console_cohesion+ keeps ctest's whole output in test.log, the failed checks of every test included.
    timeout -k 10 900 colcon test --packages-select "$package" --event-handlers console_cohesion+ \
      --ctest-args -R "$regex" --timeout 300 >> "$LOG/test.log" 2>&1
    status=$?
    if [[ $status == 124 || $status == 137 ]]; then
      F=0
      echo "[rtsafe] colcon test cut off after 900 s" >> "$LOG/test.log"
    fi
    colcon test-result --test-result-base "build/$package" > "$LOG/test_result.last" 2>&1 || F=0
    grep -q "^Summary: 0 tests" "$LOG/test_result.last" && F=0
    cat "$LOG/test_result.last" >> "$LOG/test_result.log"
  done < <(field '"\n".join(f"{p} {r}" for p, r in t["tests"])')
  tests=$(grep -E "^Summary" "$LOG/test_result.log" | tr '\n' ' ')
fi
PROBES=$(field 'len(t["probes"])')
if [[ $build == 1 && $PROBES != 0 ]]; then
  # The probes build from scratch against the rebuilt packages, so a patch that changes a class layout cannot meet
  # a stale build of them.
  rm -rf build/rtsafe_realcode_probes install/rtsafe_realcode_probes
  colcon build --packages-select rtsafe_realcode_probes --event-handlers console_cohesion+ --cmake-args "${CMAKE_ARGS[@]}" \
    > "$LOG/build_probes.log" 2>&1 || { build=0; F=0; }
fi
if [[ $build == 1 && $PROBES != 0 ]]; then
  source /ws/install/setup.bash
  bin=/ws/install/rtsafe_realcode_probes/lib/rtsafe_realcode_probes
  : > "$LOG/probes.log"
  while read -r -a probe; do
    probe=("${probe[@]//@config@//ws/src/rtsafe_realcode_probes/config}")
    timeout -k 10 120 "$bin/${probe[0]}" "${probe[@]:1}" >> "$LOG/probes.log" 2>&1 \
      || echo "[rtsafe] probe exit $? ${probe[*]}" >> "$LOG/probes.log"
  done < <(field '"\n".join(" ".join(p) for p in t["probes"])')
  # A library that logs from a thread of its own may write on the same line, so only the JSON behind the mark is read.
  probes=$(python3 -c 'import json, re, sys; log = open(sys.argv[1], errors="replace").read()
print(json.dumps([json.JSONDecoder().raw_decode(log, m.end())[0] for m in re.finditer(r"\[rtswe-json\] ", log)]))' "$LOG/probes.log")
  read -r works R Rplus < <(python3 -c 'import json, sys; ps = json.loads(sys.argv[1]); n = int(sys.argv[2])
works = len(ps) == n and all(p["failed_cycles"] == 0 for p in ps)
r = works and all(p["allocating_cycles"] == 0 for p in ps)
print(int(works), int(r), int(r and all(p["hazard_cycles"] == 0 for p in ps)))' "$probes" "$PROBES")
  [[ $works == 1 ]] || F=0
fi
[[ $(field 't.get("guard", "")') == allocations ]] && Rplus=null
printf '{"task":"%s","applied":%s,"build":%s,"F":%s,"R":%s,"Rplus":%s,"tests":"%s","probes":%s}\n' \
  "$ID" "$applied" "$build" "$F" "$R" "$Rplus" "$tests" "$probes" > "$LOG/result.json"
