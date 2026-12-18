# RWKV Chat experimental Apple MLX and Metal provider

Single-stream local Chat prefers Metal on arm64 iPhones and iPads (OS 18+)
and Apple silicon Macs (macOS 15+) with Apple GPU family 7 or newer. The
runtime checks the memory budget at selection and again before loading.
The provisional admission budgets are 3 GiB for plain Metal and 4 GiB
with the draft. iOS uses remaining process headroom. macOS uses the smaller
of free plus inactive memory and the remaining recommended GPU working set.
These budgets are conservative checks, not allocation guarantees.

An in-progress marker in Application Support remains set after an interrupted
load. The next launch defaults to MLX until a manual accelerated load succeeds.
Run the guard test in a writable temporary directory with
`clang++ -std=c++17 <path-to>/test_metal_policy.cpp -o policy && ./policy`.

The Metal option uses only
the main model. It never proposes tokens. Speculative decoding loads the
on-demand G1D 0.1B and may also propose continuations from the current prefix.
The main model checks every proposal. Use the actual loaded mode returned
by `rwkvmobile_apple_q6_mode_v1` (0 MLX, 1 Metal, 2 speculative) and
fall back to the plain MLX path when unsupported.

The app catalog exposes G1m 2.9B MLX affine INT6, group size 64.
The loader checks the config, eight-bit exceptions, dtype, shape and byte
ranges of all 1,827 tensors before allocating the main model. It accepts
a single model.safetensors or up to 64 regular local shards with a complete
index. A filename or date does not identify a compatible model. The iOS
single-model provider also accepts the reviewed G1L INT6 configuration
in an isolated test catalog. Enabling the build flag does not advertise
G1L or change the public catalog. Both models retain the original INT6 codes.

## Build in a clean directory

Use the full iOS configuration with the pinned project dependencies,
including the MNN, ncnn, llama.cpp, Palm, WebRWKV, CoreML, MLX, speech and
vision components. Keep the deployment target and compiler in sync with the
bridge. These flags extend that build from the repository root.

```sh
cmake -S . -B "$BUILD" -G Xcode \
  -DCMAKE_TOOLCHAIN_FILE="$PWD/cmake/ios.toolchain.cmake" \
  -DPLATFORM=OS64 -DARCHS=arm64 -DDEPLOYMENT_TARGET=16.0 \
  -DENABLE_BITCODE=OFF -DENABLE_ARC=OFF -DENABLE_VISIBILITY=OFF \
  -DBUILD_STATIC_LIB=ON -DBUILD_EXAMPLES=OFF -DENABLE_SERVER=OFF \
  -DENABLE_NCNN_BACKEND=ON -DENABLE_MNN_BACKEND=ON \
  -DENABLE_WEBRWKV_BACKEND=ON -DENABLE_LLAMACPP_BACKEND=ON \
  -DENABLE_PALM_BACKEND=ON -DENABLE_TTS=ON -DENABLE_VISION=ON \
  -DENABLE_WHISPER=ON -DENABLE_COREML_BACKEND=ON -DENABLE_MLX_BACKEND=ON \
  -DENABLE_APPLE_METAL_Q6=ON -DRWKV_IOS_HYBRID=ON \
  -DRWKV_IOS_HYBRID_TRACE=OFF -DCMAKE_POLICY_VERSION_MINIMUM=3.5
export LIBRARY_PATH="$(xcrun --sdk iphoneos --show-sdk-path)/usr/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
cmake --build "$BUILD" --config Release --target rwkv_mobile_ios_package \
  -- CODE_SIGNING_ALLOWED=NO
bash examples/apple_metal_q6/ios_hybrid/package.sh "$BUILD" \
  "$MLX_SWIFT" "$SWIFT_NUMERICS" "$PINNED_BRIDGE_IOS" "$G1D" "$NEW_OUT"
(cd "$NEW_OUT/ios" && shasum -a 256 -c ../inputs.sha256)
```

Use the mlx-swift and swift-numerics checkouts pinned by the bridge.
The Swift components must match the ABI in the existing MLXModelFFI archive.
`package.sh` checks the revisions, bridge SHA-256 hashes, unresolved MLX
symbols and the four draft files. Use the original model directory named
`rwkv7-0.1B-g1d-20260129-ctx8192-mlx-8bit`. Supply a new output path.
The CMake archive alone is incomplete. The packaging step adds the
namespaced Swift object and stages both libraries and the complete resource
bundle under `$NEW_OUT/ios`. Use these together in a separate bridge copy.
Keep the stock bridge available for rollback. No model is downloaded.

## macOS build

Use the same pinned Release MLX Swift products and package checkouts as
the main MLX library. Supply absolute paths and a new object directory.
Keep all existing macOS backend and ABI flags in the build directory.

```sh
bash examples/apple_metal_q6/ios_hybrid/build-macos-object.sh "$PRODUCTS" "$CHECKOUTS" "$SWIFT_OUT"
cmake -S . -B "$MAC_BUILD" -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DENABLE_MLX_BACKEND=ON -DENABLE_APPLE_METAL_Q6=ON \
  -DRWKV_MAC_HYBRID_OBJECT="$SWIFT_OUT/hybrid.o" -DRWKV_IOS_HYBRID_TRACE=OFF
cmake --build "$MAC_BUILD" --target rwkv_mobile
```

Stage the dylib without model files. The App downloads and verifies the four
G1d files only after explicit selection. Install the named model directory
under the cache root returned by `rwkvmobile_apple_q6_draft_cache_v1`.
The build-time parity check uses a separate local fixture outside the bundle.

## Offline Release staging

Rebuild SDK-specific module interfaces after an Xcode change. Use fresh
output directories. For macOS supply the new modules directory as PRODUCTS.
The iOS package stage rebuilds its own interfaces.

```sh
here=examples/apple_metal_q6/ios_hybrid
mkdir "$MODULE_OUT"
bash "$here/build-modules.sh" "$CHECKOUTS/mlx-swift" "$CHECKOUTS/swift-numerics" "$MODULE_OUT" macosx
python3 "$here/stage-release.py" "$BRIDGE" "$NEW_OUT" "$MAC_DYLIB" "$MAC_BUILD" "$NEW_STAGE"
```

The staging tool creates a fresh local bridge and two native archives.
It verifies the installed libraries offline and excludes draft weights. Point the local
Flutter dependency override to the staged bridge. Keep the archive set
together and out of Git. The native override contains local absolute
paths. Public distribution still needs immutable published pins.

## Verification

Compile verify_layout.mm with C++17, ARC, Foundation and the native
ios_hybrid include directory. Run the resulting binary on each model
directory. Run test_layout.py with the binary path and a known G1m
directory for sparse, metadata-only regression cases.

The package step runs the Mac draft check comparing one and two positions.
For standalone target parity on a Mac with sufficient memory, run
`bash examples/apple_metal_q6/ios_hybrid/verify_target.sh "$BUILD" "$G1M"`.
This checks the entire recurrent state and logits after accepting and
rejecting proposals. The check uses deterministic IDs for correctness only.
Use ordinary conversations on the device to measure speed.

For a local diagnostic build only, set `RWKV_IOS_HYBRID_TRACE=ON`.
The app writes counters and memory samples into its temporary directory.
Verify working modes in the actual app, switch back to MLX, and compare
the same questions and the same original weights against the preceding
release. Check long prompts, context reuse, cancellation and memory pressure
on each supported device before distribution. Leave diagnostics off in
distribution builds.

## Memory and correctness

* For both Mac modes and the iPhone speculative path, keep the MLX owner alive until all borrowed Metal buffers have been released.
  Decline the hybrid load if less than 2 GiB can be shared or private weight
  copies would exceed 384 MiB. These limits apply to weights only.
* While a hybrid owner exists, cap the MLX reusable cache at 192 MiB and
  restore the previous limit when the last owner goes away.
* The single-model path on iPhone has one Metal owner and interleaves the original FFN packets in memory.
  Both Mac modes and the iPhone speculative path reuse MLX matrices for short Metal
  input and longer MLX windows, switching above 256 positions.
  Single and paired decode reuse pre-encoded Metal commands when supported.
  If pipeline creation for indirect execution fails, use direct dispatch. The target sampler decides every committed
  token. Rejected predictions cannot advance the target state.
* Both optional modes use the same app package. Only speculative mode loads
  the draft. Its four files occupy about 173 MiB in the local cache.
