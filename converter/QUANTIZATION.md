# RWKV7 GGUF conversion

For direct adaptive Q4_0 (scheme C), run:

```sh
python convert_rwkv_pth_to_gguf.py model.pth rwkv_vocab_v20230424.txt \
  --outtype q4_0 --outfile model-Q4_0.gguf
```

This writes the final GGUF in row batches (default 256), automatically maps
zip-format PTH checkpoints, and accepts the optional native GGML library.
The vocabulary embedding and output head use Q4_0. The first block's
time-mix output projection uses Q8_0. Other main projections use Q4_0.

The converter samples up to 256 evenly spaced embedding rows and compares
their input LayerNorm outputs before and after ordinary Q4_0. A channel
qualifies if it contributes at least 5% of the sampled squared error after
applying the learned LayerNorm gain. Protection triggers when the qualifying
group contributes at least half of the total. Selected indices are logged.
The converter refines shared scales in the affected 32-value blocks and keeps
a row change only when it lowers the full gain-weighted LayerNorm error.
This weight-only heuristic needs no calibration text. Its quality on a new
checkpoint can be checked with a held-out perplexity evaluation.

The converter accepts a PTH file and a vocabulary file as positional arguments.
The existing single-format conversion remains the default. `--mmap` requires a
zip-format checkpoint supported by the installed PyTorch version.

```sh
python convert_rwkv_pth_to_gguf.py model.pth rwkv_vocab_v20230424.txt \
  --outtype q8_0 --outfile model-Q8_0.gguf --mmap --chunk-rows 256
```

`--chunk-rows` defers BF16 expansion until the output tensor or row batch is
needed. Q8_0 keeps blocks of 32, half-away-from-zero rounding, FP16 scales, and
the original F32 exceptions. BF16 output can retain the source BF16 payload
without expanding each matrix to FP32. This path currently requires RWKV7.

For a compatible local GGML library, add `--native-quant-library /path/to/libggml-base.so`.
This selects the native CPU Q8_0 reference kernel. The converter checks the
32-element / 34-byte Q8_0 layout and each returned payload size. The NumPy path
remains available without a native library.

For a lower process-memory budget, add `--use-temp-file` and use smaller row
batches, such as 64. This trades extra temporary-file I/O for lower memory.
Set `TMPDIR` to a directory with capacity for another complete output file.

Export multiple formats with one checkpoint load and one Python process:

```sh
python convert_rwkv_pth_to_gguf.py model.pth rwkv_vocab_v20230424.txt \
  --outtypes bf16 q8_0 --outfile 'model-{ftype}.gguf' --mmap --chunk-rows 1024
```

Multiple formats require unique explicit types and an output directory or the
`{ftype}` template. `auto` is available through the single-format `--outtype`
option. Existing split-output options still apply separately to each format.
For Q4_K_M, export BF16 and use the existing compatible `llama-quantize` tool;
the Q4 algorithm and mixed-precision policy are unchanged by these options.

Run the focused numerical checks from this directory:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest test_quantize_rows
```

Validation covers official G1d 0.1B (`rwkv7-g1d-0.1b-20260129-ctx8192.pth`),
Python 3.10.19, PyTorch 2.6.0 CPU, NumPy 1.26.4, and GGUF 0.19.0 on local WSL.
BF16, F16, and Q8_0 payloads match the unmodified converter byte for byte. Larger
checkpoints, other generations, GPU conversion, and vendor calibration pipelines
need their own measurements. Record both conversion time and full process time;
Python/PyTorch startup is a substantial part of a small-model run.
