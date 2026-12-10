#!/usr/bin/env bash
# Build one candidate kernel.hpp into a kernel's test with gcov instrumentation, run the test and print gcov's JSON
# report of kernel.hpp (one line, or nothing when the build or the run fails):
#   competition/rtsafe/scorer/coverage_kernel.sh <kernel dir with test.cpp> <candidate.hpp>
# Each line entry has "count" (how often it ran) and "unexecuted_block" (true when some block on it never ran, as in
# a one-line `if (rare) { v.push_back(x); }`). coverage.py turns it into the coverage of the real-time functions.
# -O0 keeps every line its own blocks. Reads malloc-guard and librtplus from $MALLOC_GUARD, like score_kernel.sh.
# The candidate is model-written code: callers run this script in a sandbox (see coverage.py).
set -u
MG=${MALLOC_GUARD:?set MALLOC_GUARD to the malloc-guard install prefix}
HERE=$(cd "$(dirname "$0")" && pwd)
DIR=$(cd "$1" && pwd)
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
cp "$2" "$TMP/kernel.hpp"
cd "$TMP"
timeout 300 ${CXX:-g++} -std=c++20 -O0 --coverage -g -Wall -I "$TMP" -I "$HERE/include" -I "$MG/include" \
  "$DIR/test.cpp" -o "$TMP/test" -L "$MG/lib" -lrtplus -lmalloc_guard -ldl > "$TMP/build.log" 2>&1 || exit 0
LD_LIBRARY_PATH="$MG/lib" timeout 60 "$TMP/test" > "$TMP/run.log" 2>&1 || exit 0
gcov --json-format --stdout --all-blocks "$TMP"/*.gcda 2> /dev/null
