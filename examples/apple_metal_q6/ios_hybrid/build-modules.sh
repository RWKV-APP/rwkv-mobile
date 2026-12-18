#!/usr/bin/env bash
# Recreate module interfaces with the selected SDK, including after Xcode upgrades.
set -euo pipefail
mlx="$(cd "$1" && pwd -P)"
num="$(cd "$2" && pwd -P)"
out="$(cd "$3" && pwd -P)"
case "$4" in
    iphoneos) target=arm64-apple-ios16.0 ;;
    macosx) target=arm64-apple-macosx15.0 ;;
    *) exit 2 ;;
esac
test "$(git -C "$mlx" rev-parse HEAD)" = 072b684acaae80b6a463abab3a103732f33774bf
test "$(git -C "$num" rev-parse HEAD)" = 0c0290ff6b24942dadb83a929ffaaa1481df04a2
cd "$out"
mkdir modules
cd modules
sdk=$(xcrun --sdk "$4" --show-sdk-path)
opts=(-parse-as-library -package-name mlx_swift -O -sdk "$sdk" -target "$target" -module-cache-path "$out/modules/cache" -I "$num/Sources/_NumericsShims/include" -I "$mlx/Source/Cmlx/include" -I "$out/modules")
for m in RealModule ComplexModule Numerics MLX MLXRandom MLXFast MLXNN;do
 case "$m" in MLX*) src="$mlx/Source/$m";;*)src="$num/Sources/$m";;esac
 find "$src" -name '*.swift' -not -path '*.docc/*' |sort > "$m.sources"
 files=();while IFS= read -r f;do files+=("$f");done < "$m.sources"
 xcrun swiftc "${opts[@]}" -module-name "$m" -emit-module -emit-module-path "$out/modules/$m.swiftmodule" "${files[@]}" > "$m.log" 2>&1 || { grep -m 7 -E 'error:' "$m.log" || tail -20 "$m.log"; exit 1; }
 echo "compiled $4 $m";done
shasum -a 256 *.swiftmodule > hashes
