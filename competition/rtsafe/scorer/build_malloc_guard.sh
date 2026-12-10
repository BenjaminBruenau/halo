#!/usr/bin/env bash
# Build malloc-guard at the commit RT-SWE-Bench pins and install it into PREFIX.
#   competition/rtsafe/scorer/build_malloc_guard.sh <prefix>
# Then builds our R+ hazard hooks (build_hazard_hooks.sh) into the same prefix.
# The kernel scorer reads both from $MALLOC_GUARD (include/ and lib/).
set -euo pipefail
PREFIX=$1
SHA=cb7c4459d1f12527c542c65433de6578df83d749
SRC=$(mktemp -d)
trap 'rm -rf "$SRC"' EXIT
git clone --quiet https://github.com/intrinsic-ai/malloc-guard.git "$SRC"
git -C "$SRC" checkout --quiet "$SHA"
cmake -S "$SRC" -B "$SRC/build" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=OFF \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" > /dev/null
cmake --build "$SRC/build" -j "$(nproc)" > /dev/null
cmake --install "$SRC/build" > /dev/null
echo "malloc-guard $SHA installed in $PREFIX"
bash "$(dirname "$0")/build_hazard_hooks.sh" "$PREFIX"
