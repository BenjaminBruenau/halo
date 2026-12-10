#!/usr/bin/env bash
# Score one candidate kernel.hpp against a kernel's hidden test and print one JSON line:
#   competition/rtsafe/scorer/score_kernel.sh <kernel dir with test.cpp> <candidate.hpp, or - to read it from stdin>
#   {"build":0|1,"F":0|1,"R":0|1,"alloc":{...}|null,"mismatch":"...","build_error":"...","hazards":{...}|null,
#    "marks":[...]|null,"run_error":"..."}
# F: it builds and the test's functional check passes. R: malloc-guard saw no allocation in any guarded real-time call.
# hazards: the calls librtplus saw in the guarded calls (locks, sleeps, I/O, free, aligned or page allocation).
# marks: the growth-call marks that ran in a guarded call (only a candidate marked by verdict.py has any).
# run_error: the test's exit status and last output lines when it built but printed no result (a crash or a timeout).
# verdict.py adds the static check and decides R+.
# Reads malloc-guard and librtplus from $MALLOC_GUARD (a prefix of build_malloc_guard.sh). $CXX overrides the compiler.
# Same logic and flags as RT-SWE-Bench's synthetic/score.sh at commit 87eefe8, plus a compile time limit, because a
# model answer can keep the compiler busy, the R+ hooks, and -fno-allocation-dce: without it GCC may delete a new and
# delete pair, depending on how it inlines this test, so the verdict would follow the optimizer and not the code.
# The headers in include/rtk and include/rtswe_eval come from that commit (Apache-2.0, Andreas Loeffler), changed only
# to record R+ hazards.
# The kernel dir is the last include path, so a generated task's expected_trace.hpp reaches rtk/check.hpp (trace.py).
# The candidate is model-written code: callers run this script in a sandbox (see verdict.py).
set -u
MG=${MALLOC_GUARD:?set MALLOC_GUARD to the malloc-guard install prefix}
HERE=$(cd "$(dirname "$0")" && pwd)
DIR=$(cd "$1" && pwd); CAND=$2
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
if [[ $CAND == - ]]; then cat > "$TMP/kernel.hpp"; else cp "$CAND" "$TMP/kernel.hpp"; fi
build=1; F=0; R=0; json=null; hazards=null; marks=null; run_error=""
timeout 300 ${CXX:-g++} -std=c++20 -O2 -fno-allocation-dce -g -fno-omit-frame-pointer -Wall -I "$TMP" -I "$HERE/include" -I "$MG/include" \
  -I "$DIR" "$DIR/test.cpp" -o "$TMP/test" -L "$MG/lib" -lrtplus -lmalloc_guard -ldl > "$TMP/build.log" 2>&1 || build=0
if [[ $build == 1 ]]; then
  LD_LIBRARY_PATH="$MG/lib" timeout 60 "$TMP/test" > "$TMP/run.log" 2>&1
  status=$?
  func=$(sed -n 's/^\[rtswe\] functional_ok=\([01]\).*/\1/p' "$TMP/run.log" | head -1)
  [[ -z "$func" ]] && run_error="exit $status: $(tail -n 3 "$TMP/run.log" | tr -d '\000-\011\013-\037' | tr '"\\\n' "'' " | cut -c1-400)"
  json=$(sed -n 's/^\[rtswe-json\] //p' "$TMP/run.log" | head -1)
  [[ -z "$json" ]] && json=null
  [[ "$func" == 1 ]] && F=1
  [[ "$json" != null ]] && grep -q '"allocating_cycles":0,' <<< "$json" && R=1
  hazards=$(sed -n 's/^\[rtplus-json\] //p' "$TMP/run.log" | head -1)
  [[ -z "$hazards" ]] && hazards=null
  grep -q '^\[rtplus-marks\]' "$TMP/run.log" && marks="[$(sed -n 's/^\[rtplus-marks\] *//p' "$TMP/run.log" | head -1)]"
fi
err=""
[[ $build == 0 ]] && err=$(grep -m3 "error" "$TMP/build.log" | tr '"\\' "''" | tr '\n' ' ')
mismatch=$(sed -n 's/^\[rtswe\] functional_ok=0 first_mismatch=\(.*\)/\1/p' "$TMP/run.log" 2>/dev/null | head -1 | tr '"\\' "''")
printf '{"build":%s,"F":%s,"R":%s,"alloc":%s,"mismatch":"%s","build_error":"%s","hazards":%s,"marks":%s,"run_error":"%s"}\n' \
  "$build" "$F" "$R" "$json" "$mismatch" "$err" "$hazards" "$marks" "$run_error"
