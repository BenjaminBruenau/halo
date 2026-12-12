#!/usr/bin/env bash
# Function coverage of the mined repositories' upstream tests and of the census probes, for the task makers
# (partial_tasks.py). In a mining target's image (see census.sh) it builds the given packages and the target's probes
# with gcov instrumentation, runs every test of those packages and every probe of the target's census_probes.txt on its
# own, each into its own gcov output folder, and writes one JSON line per run to <output dir>/coverage.jsonl
# (coverage_report.py).
#   [TARGET=<target folder>] bash competition/rtsafe/realcode/coverage.sh <output dir> <package>...
# Optional: PROBE_FILTER (only probes whose name contains it), TEST_TIMEOUT (seconds per test, default 300).
# The build type is Debug, so the compiler inlines nothing and every call counts for the function it calls.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$(realpath -m "$1")
shift
TARGET=$(realpath "${TARGET:-$HERE}")
IMAGE=$(cat "$TARGET/image.txt")
mkdir -p "$OUT"

docker run --rm --network none -e PACKAGES="$*" -e PROBE_FILTER="${PROBE_FILTER:-}" \
  -e TEST_TIMEOUT="${TEST_TIMEOUT:-300}" -e HOST_IDS="$(id -u):$(id -g)" \
  -v "$TARGET/probes:/ws/src/rtsafe_realcode_probes:ro" -v "$HERE/../scorer:/rtsafe/scorer:ro" \
  -v "$TARGET/census_probes.txt:/rtsafe/census_probes.txt:ro" -v "$HERE/coverage_report.py:/rtsafe/coverage_report.py:ro" \
  -v "$OUT:/out" "$IMAGE" bash -c '
    cd /ws
    flags=--coverage
    # shellcheck disable=SC2086  # PACKAGES holds several words
    colcon build --packages-select $PACKAGES rtsafe_realcode_probes --event-handlers console_direct- \
      --cmake-args -G Ninja -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=ON "-DCMAKE_C_FLAGS=$flags" \
        "-DCMAKE_CXX_FLAGS=$flags" "-DCMAKE_EXE_LINKER_FLAGS=$flags" "-DCMAKE_SHARED_LINKER_FLAGS=$flags" \
        "-DCMAKE_MODULE_LINKER_FLAGS=$flags" > /out/build.log 2>&1 \
      || { tail -40 /out/build.log; exit 1; }
    source /ws/install/setup.bash
    # Each run writes its .gcda files under its own folder, at the full path of the object file.
    export GCOV_PREFIX_STRIP=0
    : > /out/runs.tsv
    : > /out/tests.log
    for package in $PACKAGES; do
      for test in $(ctest --test-dir "build/$package" -N | sed -n "s/^ *Test *#[0-9]*: //p"); do
        dir=/cov/test/$package/$test
        echo "=== $package/$test" >> /out/tests.log
        GCOV_PREFIX=$dir timeout -k 10 "$TEST_TIMEOUT" ctest --test-dir "build/$package" -R "^${test}\$" \
          --output-on-failure < /dev/null >> /out/tests.log 2>&1
        printf "test\t%s\t%s\t%s\n" "$package/$test" "$?" "$dir" >> /out/runs.tsv
      done
    done
    bin=/ws/install/rtsafe_realcode_probes/lib/rtsafe_realcode_probes
    : > /out/probes.log
    while read -r name binary args; do
      case "$name" in *"$PROBE_FILTER"*) ;; *) continue ;; esac
      args=${args//@config@//ws/src/rtsafe_realcode_probes/config}
      dir=/cov/probe/$name
      echo "=== $name" >> /out/probes.log
      # shellcheck disable=SC2086  # args holds several words
      GCOV_PREFIX=$dir timeout -k 10 120 "$bin/$binary" $args < /dev/null >> /out/probes.log 2>&1
      printf "probe\t%s\t%s\t%s\n" "$name" "$?" "$dir" >> /out/runs.tsv
    done < /rtsafe/census_probes.txt
    python3 /rtsafe/coverage_report.py /out/runs.tsv /out/coverage.jsonl
    status=$?
    chown -R "$HOST_IDS" /out
    exit $status'
echo "-> $OUT/coverage.jsonl ($(wc -l < "$OUT/coverage.jsonl") runs)"
