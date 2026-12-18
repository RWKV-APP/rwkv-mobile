"""Compare two pinned RWKV7 converters in separate processes on one Linux host."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

CPU_REV = "9ecfad9cea38bd0996e2c7cdc69e1fabc27c039a"
GPU_REV = "ab7a79ec1f17c89cda8eb2f66e907d2e72014973"
G1M_29B = "1125ce1bc4f78d250481f0bbb5e095d1ae5768849fae0c58b196dd4ab9a36e9e"


def stage(root):
    """Materialize the two local Git revisions without switching worktrees."""
    repo = Path(__file__).resolve().parents[1]
    hashes = {}
    common = "convert_rwkv_pth_to_gguf.py"
    for tag, rev, extra in (("cpu", CPU_REV, "rwkv7_q4.py"),
                            ("gpu", GPU_REV, "convert_rwkv_pth_to_gguf_gpu.py")):
        directory = root / tag
        directory.mkdir()
        for name in (common, extra):
            data = subprocess.check_output(["git", "-C", str(repo), "show", f"{rev}:converter/{name}"])
            if name == "rwkv7_q4.py":
                # Older PyTorch has no uint16. Reinterpret bytes after moving to NumPy.
                data = data.replace(b"view(torch.uint16).numpy()", b"view(torch.int16).numpy().view(np.uint16)")
            (directory / name).write_bytes(data)
            hashes[f"{tag}/{name}"] = hashlib.sha256(data).hexdigest()
    (root / "sources.json").write_text(json.dumps(hashes, indent=2))


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 23), b""):
            h.update(chunk)
    return h.hexdigest()


# Normalize pathlib with torch 2.1 mmap and keep allocation statistics per process.
launch = """
import os,runpy,sys,torch
fn=torch.load
torch.load=lambda f,*a,**kw:fn(os.fspath(f),*a,**kw)
sys.argv=sys.argv[1:]
sys.path.insert(0,os.path.dirname(sys.argv[0]))
runpy.run_path(sys.argv[0],run_name='__main__')
print('GPU_ALLOCATED',torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0)
"""


def run(root, model, vocab, lib, backend, fmt):
    label = backend + "_" + fmt
    path = root / (label + ".gguf")
    log = root / (label + ".log")
    if path.exists() or log.exists():
        raise FileExistsError(label)
    gpu = backend == "gpu"
    script = root / backend / ("convert_rwkv_pth_to_gguf_gpu.py" if gpu else "convert_rwkv_pth_to_gguf.py")
    args = ["--gpus", "1"] if gpu else ["--mmap", "--chunk-rows", "256", "--native-quant-library", str(lib)]
    env = os.environ.copy()
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    # --gpus 1 uses the first device made visible by the caller.
    search = env.get("LD_LIBRARY_PATH")
    env["LD_LIBRARY_PATH"] = str(lib.parent) + (os.pathsep + search if search else "")
    with log.open("xb") as out:
        start = time.monotonic()
        proc = subprocess.Popen([sys.executable, "-B", "-c", launch, str(script), str(model), str(vocab),
                                 "--model-name", model.stem, "--outtype", fmt, "--outfile", str(path), *args],
                                cwd=root, env=env, stdout=out, stderr=subprocess.STDOUT)
        _, status, usage = os.wait4(proc.pid, 0)
        proc.returncode = os.waitstatus_to_exitcode(status)
        elapsed = time.monotonic() - start
    tail = log.read_text(errors="replace")[-1200:]
    if proc.returncode:
        print(tail, flush=True)
        return dict(error=proc.returncode)
    return dict(seconds=round(elapsed, 3), rss_MiB=round(usage.ru_maxrss/1024, 2), bytes=path.stat().st_size,
                peak_cuda_MiB=round(int(tail.split("GPU_ALLOCATED ")[-1].split()[0]) / 2**20, 2),
                sha256=digest(path))


def score(root, model, results):
    import gguf
    import numpy as np
    import torch
    from gguf.quants import dequantize
    w = torch.load(str(model), map_location="cpu", mmap=True, weights_only=True)
    keys = {"token_embd.weight": "emb.weight", "output.weight": "head.weight"}
    # Same 194 major matrices for both recipes, independent of LoRA storage.
    for i in range(32):
        for family, names in (("att", ["key", "value", "receptance", "output"]), ("ffn", ["key", "value"])):
            for name in names:
                prefix = "time_mix" if family == "att" else "channel_mix"
                keys[f"blk.{i}.{prefix}_{name}.weight"] = f"blocks.{i}.{family}.{name}.weight"
    readers = {k: {t.name: t for t in gguf.GGUFReader(str(root / (k + ".gguf"))).tensors}
               for k, v in results.items() if "error" not in v}
    errors = {k: 0.0 for k in readers}
    diff = {}
    types = {k: {} for k in readers}
    norm = 0.
    for name, src in keys.items():
        x = w[src]
        step = max(len(x) // 32, 1)
        f = x[::step].float().numpy().astype(np.float64)
        norm += np.square(f).sum()
        decoded = {}
        for k, tensors in readers.items():
            t = tensors[name]
            typ = t.tensor_type.name
            types[k][typ] = types[k].get(typ, 0) + 1
            a = dequantize(np.ascontiguousarray(t.data[::step]), t.tensor_type).astype(np.float64)
            if a.shape != f.shape or not np.isfinite(a).all():
                raise ValueError((name, k, a.shape, f.shape))
            decoded[k] = a
            errors[k] += np.square(a-f).sum()
        for first, second in [("cpu_q8_0", "gpu_q8_0"), ("cpu_q4_0", "gpu_q4_k_m")]:
            if first in decoded and second in decoded:
                delta = decoded[first] - decoded[second]
                pair = f"{first} vs {second}"
                diff[pair] = diff.get(pair, 0.0) + np.square(delta).sum()
    for k, v in errors.items():
        results[k].update(relative_l2=float(np.sqrt(v / norm)), types=types[k])
    return {k: float(np.sqrt(v / norm)) for k, v in diff.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path, help="G1m 2.9B 20261130 PTH")
    cli.add_argument("vocab", type=Path)
    cli.add_argument("--native-library", type=Path, help="ggml-base native quantization library")
    cli.add_argument("output", type=Path, help="new private directory")
    cli.add_argument("--prepare-only", action="store_true", help="check model and extract scripts only")
    args = cli.parse_args()
    model, vocab, root = (p.resolve() for p in (args.model, args.vocab, args.output))
    lib = args.native_library.resolve() if args.native_library else None
    if not args.prepare_only and not sys.platform.startswith("linux"):
        cli.error("timed comparison needs Linux / WSL2 with CUDA")
    if not model.is_file() or not vocab.is_file() or (not args.prepare_only and (not lib or not lib.is_file())):
        cli.error("all input files must exist")
    if digest(model) != G1M_29B:
        raise ValueError("source digest mismatch")
    root.mkdir(parents=True)
    stage(root)
    if args.prepare_only:
        sys.exit(0)
    print("source verified", flush=True)
    results = {}
    for b, q in [("cpu", "q8_0"), ("gpu", "q8_0"), ("gpu", "q4_k_m"), ("cpu", "q4_0")]:
        name = f"{b}_{q}"
        results[name] = run(root, model, vocab, lib, b, q)
        print(name, results[name], flush=True)
        (root / "conversion.json").write_text(json.dumps(results, indent=2))
    diff = score(root, model, results)
    final = dict(source_sha256=G1M_29B, results=results, differences=diff)
    (root / "scores.json").write_text(json.dumps(final, indent=2))
    print(json.dumps(final), flush=True)
    sys.exit(int(any("error" in v for v in results.values())))
