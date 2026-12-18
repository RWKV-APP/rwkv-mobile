#!/usr/bin/env bash
# Use the same swift-numerics, mlx-swift and modules as the host MLX library.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
modules="${1:?Release products required}"
sp="${2:?SPM checkouts required}"
out="${3:?fresh Swift scratch directory required}"
mkdir "$out"
cd "$out"
cp "$here"/swift/*.swift .
sed -i '' 's/#if os(iOS) \&\& arch(arm64)/#if (os(iOS) || os(macOS)) \&\& arch(arm64)/g' FFI.swift
xcrun swiftc -parse-as-library -module-name RWKVAirHybrid -O -whole-module-optimization \
  -target arm64-apple-macosx15.0 -sdk "$(xcrun --sdk macosx --show-sdk-path)" \
  -module-cache-path "$PWD/cache" -I "$modules" \
  -I "$sp/swift-numerics/Sources/_NumericsShims/include" -I "$sp/mlx-swift/Source/Cmlx/include" \
  -emit-object -o hybrid.o *.swift
