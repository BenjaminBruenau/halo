#!/usr/bin/env bash
# Build the census probes of a mining target in its image, run every listed probe and collect one JSON line per probe
# into <output dir>/census.jsonl, with the full log beside it as census.log.
#   [TARGET=<target folder>] bash competition/rtsafe/realcode/census.sh <output dir> [probe name filter]
# A target folder holds image.txt (the image's tag), probes/ (a colcon package named rtsafe_realcode_probes) and
# census_probes.txt (one probe per line: <probe name> <probe binary> <arguments>, @config@ stands for probes/config).
# The default target is this folder (the ros2_control family), the others are in targets/.
# The ros2_control family's controller_probe takes <plugin> <controller name> <params file> <guarded cycles> [interface=value ...],
# cm_probe and hw_probe take <guarded cycles> <calculate_dynamics 0|1> <joint name>..., lib_probe takes
# <probe name> <guarded cycles>.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$(realpath -m "$1")
FILTER=${2:-}
TARGET=$(realpath "${TARGET:-$HERE}")
IMAGE=$(cat "$TARGET/image.txt")
mkdir -p "$OUT"

PROBES=$(cat "$TARGET/census_probes.txt")

docker run --rm --network none -e PROBES="$PROBES" -e FILTER="$FILTER" -e HOST_IDS="$(id -u):$(id -g)" \
  -v "$TARGET/probes:/ws/src/rtsafe_realcode_probes:ro" -v "$HERE/../scorer:/rtsafe/scorer:ro" -v "$OUT:/out" \
  "$IMAGE" bash -c '
    cd /ws
    colcon build --packages-select rtsafe_realcode_probes --event-handlers console_direct- \
      --cmake-args -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo > /out/build.log 2>&1 \
      || { tail -40 /out/build.log; exit 1; }
    source /ws/install/setup.bash
    bin=/ws/install/rtsafe_realcode_probes/lib/rtsafe_realcode_probes
    : > /out/census.log
    while read -r name binary args; do
      case "$name" in *"$FILTER"*) ;; *) continue ;; esac
      echo "=== $name" >> /out/census.log
      args=${args//@config@//ws/src/rtsafe_realcode_probes/config}
      # shellcheck disable=SC2086  # args holds several words
      timeout -k 10 120 "$bin/$binary" $args >> /out/census.log 2>&1 || echo "=== $name exit $?" >> /out/census.log
    done <<< "$PROBES"
    sed -n "s/^\[rtswe-json\] //p" /out/census.log > /out/census.jsonl
    chown -R "$HOST_IDS" /out'
echo "-> $OUT/census.jsonl ($(wc -l < "$OUT/census.jsonl") probes)"
