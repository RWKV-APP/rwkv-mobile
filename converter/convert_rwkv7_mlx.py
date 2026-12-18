"""Convert a BF16 RWKV7 G1m checkpoint into an indexed MLX affine model.

The W6 template supplies the tensor schema, tokenizer and fixed W8 exceptions.
All tensor values come from the input checkpoint. An optional budget promotes
whole matrices (the granularity supported by the MLX loader) to six bits.
"""
import argparse
import json
import math
from pathlib import Path
import re
import shutil
import struct

import mlx.core as mx
import numpy as np
import torch


def source_key(key):
    if key in ("model.embeddings.weight", "lm_head.weight"):
        return ("emb.weight" if key.startswith("model.") else "head.weight"), False
    if key.startswith("model.norm."):
        return key.replace("model.norm.", "ln_out."), False
    _, _, layer, op, tail = key.split(".", 4)
    prefix = f"blocks.{int(layer)}."
    if op != "attn":
        return prefix + {"pre_norm": "ln0", "attn_norm": "ln1", "ffn_norm": "ln2",
                         "ffn": "ffn"}[op] + "." + tail, False
    prefix += "att."
    lora = re.fullmatch(r"([agvw])_lora\.lora\.(0\.weight|2\.weight|2\.bias)", tail)
    if lora:
        number = {"0.weight": "1", "2.weight": "2", "2.bias": "0"}[lora[2]]
        return prefix + lora[1] + number, number != "0"
    part, dot, rest = tail.partition(".")
    name = {"g_norm": "ln_x", "k_proj": "key", "v_proj": "value",
            "r_proj": "receptance", "o_proj": "output"}.get(part, part)
    return prefix + name + dot + rest, False


def schema(template):
    config = json.loads((template / "config.json").read_text())
    q = config["quantization"]
    if (config["model_type"], q["mode"], q["bits"], q["group_size"]) != ("rwkv7", "affine", 6, 64):
        raise ValueError("expected RWKV7 W6 affine / group 64 template")
    if q != config.get("quantization_config", q):
        raise ValueError("ambiguous quantization settings")
    index = json.loads((template / "model.safetensors.index.json").read_text())
    mapping = index["weight_map"]
    headers = {}
    for file in sorted(set(mapping.values())):
        if not re.fullmatch(r"model-[\d-]+\.safetensors", file):
            raise ValueError(file)
        with (template / file).open("rb") as f:
            size, = struct.unpack("<Q", f.read(8))
            if size > 32 << 20:
                raise ValueError("excessive header length")
            header = json.loads(f.read(size))
        header.pop("__metadata__", None)
        if set(header) != {k for k, v in mapping.items() if v == file}:
            raise ValueError("inconsistent shard index")
        headers.update(header)
    return config, index, headers


def matrix_profile(tensor, bits):
    # Deterministic output-row sample, all input channels. Compare the
    # reconstruction error before and after promotion, including its tail.
    rows, cols = tensor.shape
    step = max(1, rows // 128)
    x = mx.array(tensor[step//2::step].float().contiguous().numpy(), dtype=mx.bfloat16)
    ref = np.asarray(x.astype(mx.float32)).astype(np.float64)
    energy = np.mean(ref**2)
    if not math.isfinite(energy) or energy == 0:
        raise ValueError("nonfinite or empty calibration matrix")

    def measure(width):
        codes = mx.quantize(x, group_size=64, bits=width, stream=mx.cpu)
        y = mx.dequantize(*codes, group_size=64, bits=width, dtype=mx.float32, stream=mx.cpu)
        error = np.mean((np.asarray(y) - ref)**2, axis=0) / energy
        # Emphasize the worst one percent of input channels.
        score = 0.5 * (error.mean() + np.sort(error)[-max(1, cols // 100):].mean())
        return float(score), float(np.sqrt(error.mean())), np.argsort(-error)[:8].tolist()

    low, low_l2, channels = measure(bits)
    high, high_l2, _ = measure(6)
    return dict(extra_bytes=rows * cols * (6-bits)//8, relative_l2=low_l2,
                promoted_l2=high_l2, worst_input_channels=channels, gain=low-high)


def select(profiles, budget):
    promoted = []
    for name in sorted(profiles, key=lambda n: (-profiles[n]["gain"], n)):
        item = profiles[name]
        if item["gain"] > 0 and item["extra_bytes"] <= budget:
            promoted.append(name)
            budget -= item["extra_bytes"]
    return promoted


def convert(source, template, output, bits, extra_mib=0):
    if bits not in (4, 5, 6) or extra_mib < 0 or (bits == 6 and extra_mib):
        raise ValueError("invalid bit width or promotion budget")
    if output.exists():
        raise FileExistsError(output)
    config, index, headers = schema(template)
    mapping = index["weight_map"]
    q = config["quantization"]
    weights = torch.load(str(source), weights_only=True, mmap=True, map_location="cpu")
    used, plan, profiles = set(), {}, {}
    for key, meta in headers.items():
        name, _, suffix = key.rpartition(".")
        if suffix in ("scales", "biases"):
            continue
        src, flip = source_key(key)
        t = weights[src]
        if t.dtype != torch.bfloat16:
            raise ValueError(f"expected BF16 in {src}")
        used.add(src)
        if flip:
            t = t.t()
        shape = meta["shape"]
        if meta["dtype"] == "U32":
            old = q.get(name, q)
            if old["bits"] not in (6, 8) or old["group_size"] != 64 or t.ndim != 2:
                raise ValueError(name)
            n, k = t.shape
            if k % 64 or shape != [n, k * old["bits"] // 32]:
                raise ValueError(f"projection mismatch {src}")
            for field in ("scales", "biases"):
                sub = name + "." + field
                if (mapping[sub] != mapping[key] or headers[sub]["shape"] != [n, k // 64]
                        or headers[sub]["dtype"] != "BF16"):
                    raise ValueError(sub)
            if extra_mib and name not in q:
                profiles[name] = matrix_profile(t, bits)
        elif meta["dtype"] == "BF16" and math.prod(shape) == t.numel():
            t = t.reshape(shape)
        else:
            raise ValueError(key)
        plan[key] = t
    # RWKV7 initializes the value residual at layer zero without the v adapter.
    unused = set(weights) - used - {f"blocks.0.att.v{i}" for i in range(3)}
    if unused:
        raise ValueError(f"unmapped source tensors {sorted(unused)[:8]}")
    promoted = select(profiles, extra_mib << 20)
    for name in promoted:
        q[name] = {"bits": 6, "group_size": 64}
        if name.endswith(".lora.0"):
            q[name.removesuffix(".lora.0") + ".down_proj"] = q[name]
    q["bits"] = bits
    config["quantization_config"] = q
    output.mkdir(parents=True)
    total = 0
    for file in sorted(set(mapping.values())):
        shard = {}
        for key, t in plan.items():
            if mapping[key] != file:
                continue
            x = mx.array(t.float().contiguous().numpy(), dtype=mx.bfloat16)
            if headers[key]["dtype"] == "U32":
                name = key.removesuffix(".weight")
                width = q.get(name, q)["bits"]
                # MLX CPU rounding reproduces the published G1m W6 tensors.
                packed = mx.quantize(x, group_size=64, bits=width, stream=mx.cpu)
                mx.eval(*packed)
                for field, value in zip(("weight", "scales", "biases"), packed):
                    shard[name + "." + field] = value
            else:
                shard[key] = x
        if set(shard) != {k for k, v in mapping.items() if v == file}:
            raise ValueError("incomplete output shard")
        total += sum(a.nbytes for a in shard.values())
        mx.save_safetensors(str(output / file), shard, metadata={"format": "mlx"})
    index["metadata"] = {"total_size": total}
    for name in ("chat_template.jinja", "generation_config.json", "tokenizer_config.json",
                 "tokenizer.json", "LICENSE", "NOTICE"):
        if (template / name).is_file():
            shutil.copyfile(template / name, output / name)
    report = dict(bits=bits, extra_mib=extra_mib, promoted=promoted, profiles=profiles,
                  total_size=total, tensor_count=len(mapping))
    for filename, data in (("model.safetensors.index.json", index),
                           ("precision.json", report), ("config.json", config)):
        (output / filename).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(f"W{bits}: {len(mapping)} tensors, {total} bytes, {len(promoted)} promotions")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("template", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--bits", type=int, choices=(4, 5, 6), required=True)
    cli.add_argument("--extra-mib", type=int, default=0, help="W6 promotion budget for W4/W5")
    args = cli.parse_args()
    torch.set_num_threads(4)
    convert(**vars(args))
