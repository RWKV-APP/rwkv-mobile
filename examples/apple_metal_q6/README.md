# Apple RWKV7 Q6 for single-stream chat

Use an arm64 Mac (macOS 15+) or iPhone (iOS 18+) with Apple family 7 or newer. The provider shares the original affine six-bit weights and mixed BF16 / eight-bit exceptions across prefill and decode. Regular decode uses two FP16 recurrent state buffers. The optional speculative path adds a third buffer to keep a proposed continuation separate from the committed state.

The loader validates the RWKV7 architecture, affine W6 quantization and tensor layout on disk. It accepts a single file or a complete index of local shards, independent of export date. The tested G1L and G1m 2.9B exports share this layout. Both use 32 layers of width 2560, 64-wide heads, FFN width 10240, and 65536 logits. These checks select a layout. Verify weight provenance separately and use trusted local exports. The loader checks tensor bounds and shapes and converts BF16 auxiliaries into the FP16 format used by the reference path. A single set of weights feeds decode and prefill. The GPU compiles the embedded Metal source on load.

## App integration and rollback

The Apple CI jobs build both providers with `ENABLE_MLX_BACKEND=ON` and `ENABLE_APPLE_METAL_Q6=ON`. See [hybrid packaging](ios_hybrid/README.md) for the local Apple candidate with the bundled draft. Its Chat client requires both `rwkvmobile_apple_q6_mode_v1` and `rwkvmobile_apple_q6_default_v1` before adding a prefix. The standalone provider below does not advertise automatic selection. Plain paths use MLX. Use `rwkv-metal-v1://` for Metal or `rwkv-metal-spec-v1://` for experimental speculation. The prefix is stripped before file access. Query the loaded model ID to display the actual mode (0 for MLX or unknown, 1 for Metal, 2 for speculation). The Chat client uses plain paths for multiple answers at load time. If a batch arrives later, Metal processes the slots serially with independent snapshots.

Speculation searches the current token history for a matching four-token suffix, then evaluates the current token and one candidate in a paired projection. Only the target sampler determines the next token. A match reuses the second state and logits. A mismatch discards the candidate and pauses prediction. Restoring a snapshot invalidates pending work. No draft model or extra download is required. Low repetition may reduce throughput. Keep the option off by default.

Unsupported models and Metal load failures use MLX. Select MLX and reload to switch back. Set `RWKV_DISABLE_METAL_Q6=1` before loading to force the control. To remove the feature, build with the Metal switch off and use the matching MLX archive and metallib. Always package the full set of platform backends for distribution. The minimal benchmark builds below are only for local tests.

## Native comparison on a Mac

Use a new OUT directory and the pinned prebuilt MLX archive and resources from the checkout. MODEL is the local model directory. IDS contains whitespace-separated decimal tokens produced by the corresponding tokenizer, with at least 512 IDs. Use the same fixture in each arm.

```sh
set -eu
: "${OUT:?}" "${MODEL:?}" "${IDS:?}"
P=src/backends/mlx/prebuilt/macos-arm64
cmake -S . -B "$OUT" -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DBUILD_STATIC_LIB=ON -DBUILD_EXAMPLES=OFF \
  -DENABLE_NCNN_BACKEND=OFF -DENABLE_WEBRWKV_BACKEND=OFF -DENABLE_LLAMACPP_BACKEND=OFF \
  -DENABLE_MNN_BACKEND=OFF -DENABLE_MLX_BACKEND=ON -DENABLE_APPLE_METAL_Q6=ON
cmake --build "$OUT" -j 8
clang++ -std=c++17 -O3 -fobjc-arc -mmacosx-version-min=15.0 -Isrc -Isrc/backends/mlx/include \
  -c examples/apple_metal_q6/bench.mm -o "$OUT/bench.o"
xcrun swiftc -target arm64-apple-macos15.0 "$OUT/bench.o" "$OUT/librwkv_mobile.a" \
  "$P/libMLXModelFFI.a" -framework Accelerate -framework Foundation -framework Metal -lc++ -o "$OUT/bench"
mkdir -p "$OUT/mlx-swift_Cmlx.bundle"
cp "$P/default.metallib" "$OUT/"
cp "$P/default.metallib" "$OUT/mlx-swift_Cmlx.bundle/"
for mode in 1 0 0 1; do "$OUT/bench" "$MODEL" "$IDS" "$OUT/paired.log" "$mode" 3 24; done
python3 examples/apple_metal_q6/compare.py "$OUT/paired.log"
```

The optional bench object is excluded from the production library. Mode 0 invokes MLX directly, 1 invokes Metal directly (failure is fatal), and 2 runs Metal then MLX in one process for a single physical-device pass. In mode 2 resident memory can be carried between arms. Use separate processes for memory comparisons.

Each ROW records mode, prefix length, trial, prefill tok/s, greedy decode tok/s, process physical footprint in MiB, thermal state, SHA-256 for final logits, state and continuation logits, and the full generated ID sequence. Trial -1 warms each length. Timing includes greedy selection but excludes setup, hashes and state verification. Each sample starts with zero state and verifies restoration by replaying token 33. Inspect load time separately. The probe checks provider execution and does not measure the Flutter UI, streaming, or chat history.

## Check boundary lengths

Use a separate, empty log and a local file containing at least 4096 valid
token IDs from the same tokenizer. Short fixtures are rejected before model
loading. Each process checks 64 prefix lengths, including both sides of the
short matrix, tile and 512-token chunk boundaries. This is a correctness
check without a warm-up. Do not use these rows to compare throughput.

```sh
for mode in 1 0; do "$OUT/bench" --parity "$MODEL" "$LONG_IDS" "$OUT/parity.log" "$mode"; done
python3 examples/apple_metal_q6/compare.py "$OUT/parity.log"
```

## Speculation checks

After the local build above, set TOKENIZER to the tokenizer path for the export. Run the two probes separately on an idle Mac. The first compares full logits and state digests after each step, including rejected predictions, restore and batch isolation. The second checks that the runtime reports the elapsed rate for a repeated sequence, including both accepted and regular steps. The synthetic sequence tests accounting and does not estimate normal chat speed.

```sh
for name in verify_pair verify_speed; do
  clang++ -std=c++17 -O3 -mmacosx-version-min=15.0 -Isrc -Isrc/backends/mlx/include \
    -c "examples/apple_metal_q6/$name.cpp" -o "$OUT/$name.o"
  xcrun swiftc -target arm64-apple-macos15.0 "$OUT/$name.o" "$OUT/librwkv_mobile.a" \
    "$P/libMLXModelFFI.a" -framework Accelerate -framework Foundation -framework Metal -lc++ -o "$OUT/$name"
done
"$OUT/verify_pair" "$MODEL"
"$OUT/verify_speed" "$MODEL" "$TOKENIZER"
```

## iPhone integration

Use the matching iOS MLX archive and metallib. Verify the mode symbol in the final linked Runner and compare actual chat replies after loading each option. Check fallback, repeated and non-repeated text, and performance across consecutive replies. Keep native probes and debug launch hooks out of the distributed App.

## Measuring an actual Chat request

Build the experimental library with the additional C++ definition `RWKV_APPLE_CHAT_TRACE=1` for diagnostics only. Use the same archive, chat template, model, prompt and settings in each App build. In the ignored Debug configuration set `SWIFT_ACTIVE_COMPILATION_CONDITIONS = $(inherited) RWKV_CHAT_TRACE RWKV_MLX_CONTROL` for MLX. Remove just `RWKV_MLX_CONTROL` for the Metal trial. Leave the automatic benchmark disabled in both. Start a fresh Debug session for each arm and send a prompt in a new, empty conversation in the real UI. Check the actual provider in each line appended to the App temporary file named in AppDelegate. Discard comparisons that silently used the same provider.

The trace counts the submitted tokens and microseconds in the Runtime speed samples. Compute phase throughput as count times 1,000,000 divided by the corresponding microseconds. Check for zero counts, history reuse, early stops and different lengths. Wall time covers Runtime::chat only. The record contains no text or token IDs. Remove the local flags and rebuild the normal archive after testing. Debug binaries, timing probes and temporary catalog entries must stay out of distribution.

## Sustained throughput

Use a fresh test build directory and the same inputs as above. Add
`-DCMAKE_OBJCXX_FLAGS=-DRWKV_METAL_TIMINGS=1` to the CMake configure step and
`-DRWKV_METAL_TIMINGS=1` to the compilation of bench.mm. The timing callback
is defined in this benchmark only. Keep the flag off for ordinary clients.

```sh
"$OUT/bench" --sustained "$MODEL" "$IDS" "$OUT/sustained.log" 0110 3 768
python3 examples/apple_metal_q6/sustained.py "$OUT/sustained.log" "$OUT/sustained.json" --order 0110
```

The order string uses 0 for MLX and 1 for Metal. Each arm loads one model,
warms it up, then runs the requested number of passes without inserted delays.
Each pass rotates 32, 64 and 512 prompt tokens, then prefills 116 tokens for
the greedy continuation. Each prompt starts with zero state. Compare prompt
lengths separately and compute total tokens divided by total stage seconds.
Keep load and validation time separate. The first and last windows contain
up to three 32-token segments. Use at least 192 steps for disjoint windows.
Process CPU time, sampled footprint and OS thermal state do not measure power.
Only the Metal provider records GPU timestamps. Zero GPU time for MLX denotes
missing instrumentation. Record rest periods and order if scheduling arms
individually on a phone. No background inference is needed.

The parser rejects truncated, reordered and inconsistent traces. It checks
prompt logits, generated IDs, final logits and complete recurrent state against
the other passes. Use at least one arm of each provider to establish parity.
Keep the same model and token fixture for all arms. This check covers the tested
inputs only.

The opt-in decoder reorders unchanged FFN value packets in RAM. It uses a
single model for both phases. On iOS a wider FFN group and deeper K tiles
are used, while macOS keeps the smaller geometry. Decode reuses two indirect
command lists so either recurrent state slot can serve as input. Setting
`RWKV_DISABLE_METAL_REPLAY=1` before loading disables only command reuse.
Buffer allocation or pipeline construction failure also falls back to direct
encoding if a working direct pipeline is available.

On Mac, full-width projections use a second kernel for two or five
32-row tiles (33–64 or 129–160 tokens). One and three tiles keep the
32-column path. This selection does not change the prompt boundaries
or the state rounding. The iOS build skips the extra pipelines.

The experimental reader uses positional reads from a single open descriptor
per shard. It splits tensors larger than 1 MiB into four non-overlapping
ranges, waits for every read, and only then converts the BF16 auxiliaries.
Compare fresh processes and keep the OS file cache and shader compilation
state in mind when timing open. File-open time is excluded from token rates.
