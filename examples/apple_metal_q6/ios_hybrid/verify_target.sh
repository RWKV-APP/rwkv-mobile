#!/usr/bin/env bash
# Standalone macOS check. A test without an MLX owner needs private weights.
set -euo pipefail
if (( $# != 2 )); then
    echo "usage: $0 CMAKE_BUILD MODEL_DIR" >&2
    exit 2
fi
here="$(cd "$(dirname "$0")" && pwd -P)"
native="$(cd "$here/../../../src/backends/metal/ios_hybrid" && pwd -P)"
test -s "$1/metal_shader.inc"
test -s "$2/config.json"
out=$(mktemp -d)
trap 'rm -f "$out/verify_target"; rmdir "$out"' EXIT
clang++ -std=c++17 -O3 -mmacosx-version-min=15.0 -fobjc-arc -I"$native" -I"$1" \
    "$here/verify_target.mm" -framework Metal -framework Foundation -o "$out/verify_target"
"$out/verify_target" "$2"
