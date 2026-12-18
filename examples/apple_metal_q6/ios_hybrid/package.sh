#!/usr/bin/env bash
# Assemble the optional iOS provider outside the checkout. Do not touch the
# installed SDK, source bridge, model store, or user's project settings.
set -euo pipefail
umask 077
if (( $# != 6 )); then
  echo "usage: $0 CMAKE_BUILD MLX_SWIFT SWIFT_NUMERICS PINNED_BRIDGE_IOS DRAFT_DIR NEW_OUT" >&2
  exit 2
fi
here="$(cd "$(dirname "$0")" && pwd -P)"
native="$(cd "$here/../../../src/backends/metal/ios_hybrid" && pwd -P)"
build="$(cd "$1" && pwd -P)"
mlx="$(cd "$2" && pwd -P)"
num="$(cd "$3" && pwd -P)"
bridge="$(cd "$4" && pwd -P)"
draft="$(cd "$5" && pwd -P)"
name=rwkv7-0.1B-g1d-20260129-ctx8192-mlx-8bit
bundle=mlx-swift_Cmlx.bundle
test "$(basename "$draft")" = "$name"
test "$(git -C "$mlx" rev-parse HEAD)" = 072b684acaae80b6a463abab3a103732f33774bf
test "$(git -C "$num" rev-parse HEAD)" = 0c0290ff6b24942dadb83a929ffaaa1481df04a2
grep -qx RWKV_IOS_HYBRID:BOOL=ON "$build/CMakeCache.txt"
test -s "$build/ios-release.a" && test -s "$build/metal_shader.inc" || exit 1
# Stale Xcode SDK paths may silently produce host objects in an arm64 archive.
# LC_BUILD_VERSION platform 2 is device iOS. Mach-O CPU type alone is ambiguous.
xcrun otool -l "$build/ios-release.a" | awk '
  $1 == "cmd" && $2 == "LC_BUILD_VERSION" { version = 1 }
  version && $1 == "platform" { if ($2 != 2 && $2 != "IOS") bad++; seen++; version = 0 }
  END { if (!seen || bad) exit 1 }
' || { echo "Expected a device iOS archive. Reconfigure with the current iPhone SDK." >&2; exit 1; }
mkdir "$6"
out="$(cd "$6" && pwd -P)"
cd "$out"
check_file() {
    test -f "$1" && test ! -L "$1"
    test "$(shasum -a 256 "$1" | cut -d' ' -f1)" = "$2" || { echo "invalid input $1" >&2; exit 1; }
}
check_file "$draft/model.safetensors" c68d60531b68291657748468b89cd16b91426bd0dd856762e8c9be923ad81ccb
check_file "$draft/vocab.txt" b6c67ac7567311a6bbe2b3fe9c65f219f9f62f35154fa6806e1807144733655d
check_file "$draft/config.json" bebd25d3a9ee00e313508b3c0248f101dc59cfb5d811da98a8240b5e812508ca
check_file "$draft/model.safetensors.index.json" d4b492cd1791306561acf22049ede152037076cbd1497398150570959c8c5749
check_file "$bridge/libMLXModelFFI.a" c890ca52088caa9ccc271ba63269427b14161e2ae10fce378954deeb810ca5c1
check_file "$bridge/$bundle/default.metallib" 1267fd1745ba64beee766581e3a0e0a9ef9dc78c3dfdc845df4b9ec6e6cbc5bb
check_file "$bridge/libncnn.a" 03f71d2cde942c53fc51525b17e72a50303881af719cd258ddfd7f1408090e4f
mkdir -p swift "ios/$bundle"
bash "$here/build-modules.sh" "$mlx" "$num" "$out" iphoneos
sdk=$(xcrun --sdk iphoneos --show-sdk-path)
cd "$out/swift"
cp "$here"/swift/*.swift .
xcrun swiftc -parse-as-library -module-name RWKVAirHybrid -O -whole-module-optimization -target arm64-apple-ios16.0 -sdk "$(xcrun --sdk iphoneos --show-sdk-path)" -module-cache-path "$PWD/cache" -I "$out/modules" -I "$num/Sources/_NumericsShims/include" -I "$mlx/Source/Cmlx/include" -emit-object -o hybrid.o *.swift >build.log 2>&1 || { grep -m 8 'error:' build.log;exit 1; }
nm -gU hybrid.o |grep -E ' T _rwkv_(air_pair|air_mlx_model_load|mlx_.*_v1)'
nm -gu hybrid.o|sort -u > required
nm -gU "$bridge/libMLXModelFFI.a" 2>/dev/null|awk '{print $NF}'|sort -u > provided
comm -23 required provided|grep -E '^_\$s[0-9]+(MLX|Numerics)|^_mlx_' > unresolved || true
head -9 unresolved
shasum -a 256 *.swift hybrid.o > patched.sha256
test ! -s unresolved
cd "$out"
env -u LIBRARY_PATH xcrun --sdk macosx clang++ -O3 -fobjc-arc -mmacosx-version-min=15.0 -std=c++17 -I"$native" -I"$build" "$here/verify_draft.mm" -framework Metal -framework Foundation -o verify_draft
./verify_draft "$draft" | tee parity.txt
xcrun libtool -static -o ios/librwkv_mobile.a "$build/ios-release.a" swift/hybrid.o 2>pack.log
ar -t ios/librwkv_mobile.a >members
for obj in c_api runtime metal_backend mlx_rwkv_backend coreml_rwkv_backend palm_backend ncnn_rwkv_backend mnn_rwkv_backend web_rwkv_backend llama_cpp_backend hybrid;do
    grep -Fxq "$obj.o" members
done
cp "$bridge"/{libMLXModelFFI.a,libncnn.a} ios/
cp "$bridge/$bundle/default.metallib" "ios/$bundle/"
(cd ios && shasum -a 256 *.a "$bundle/default.metallib") >inputs.sha256
grep -E '^RWKV_IOS_HYBRID(_TRACE)?:BOOL' "$build/CMakeCache.txt" >flags.txt
cat flags.txt

