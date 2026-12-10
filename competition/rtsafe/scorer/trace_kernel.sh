#!/usr/bin/env bash
# Build one candidate kernel.hpp into a kernel's test with RTK_TRACE_RECORD, run it and print the values the test
# passed to rtk::trace, one "[rtk-trace] <hex value> <label>" line each, then the test's "[rtswe] functional_ok" line
# (nothing when the build or the run failed):
#   competition/rtsafe/scorer/trace_kernel.sh <kernel dir with test.cpp> <candidate.hpp>
# The compiler flags are those of score_kernel.sh, so the recorded values are the ones a scored build computes.
# Reads malloc-guard and librtplus from $MALLOC_GUARD, like score_kernel.sh.
# The candidate is model-written code: callers run this script in a sandbox (see trace.py).
set -u
MG=${MALLOC_GUARD:?set MALLOC_GUARD to the malloc-guard install prefix}
HERE=$(cd "$(dirname "$0")" && pwd)
DIR=$(cd "$1" && pwd)
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
cp "$2" "$TMP/kernel.hpp"
timeout 300 ${CXX:-g++} -std=c++20 -O2 -fno-allocation-dce -g -fno-omit-frame-pointer -Wall -DRTK_TRACE_RECORD \
  -I "$TMP" -I "$HERE/include" -I "$MG/include" \
  "$DIR/test.cpp" -o "$TMP/test" -L "$MG/lib" -lrtplus -lmalloc_guard -ldl > "$TMP/build.log" 2>&1 || exit 0
LD_LIBRARY_PATH="$MG/lib" timeout 60 "$TMP/test" > "$TMP/run.log" 2>&1
grep -a '^\[rtk-trace\] \|^\[rtswe\] functional_ok=' "$TMP/run.log" || true
