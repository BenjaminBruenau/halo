#!/usr/bin/env bash
# Build librtplus.so, the hazard hooks of R+, into PREFIX/lib, next to malloc-guard.
#   competition/rtsafe/scorer/build_hazard_hooks.sh <prefix>
set -euo pipefail
PREFIX=$1
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$PREFIX/lib"
${CC:-gcc} -std=gnu11 -O2 -g -fPIC -shared -U_FORTIFY_SOURCE -Wall -Wextra -Werror -I "$HERE/include" \
  "$HERE/rtplus/hazard_hooks.c" -o "$PREFIX/lib/librtplus.so" -ldl
echo "librtplus.so installed in $PREFIX/lib"
