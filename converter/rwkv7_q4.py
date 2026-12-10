"""Streaming RWKV7 Q4_0 conversion with embedding protection before the input LayerNorm."""
import ctypes
import logging
import mmap
import os
import sys
import tempfile
from pathlib import Path

import gguf
import numpy as np
import torch

Q = gguf.GGMLQuantizationType
logger = logging.getLogger(__name__)


def tensor_type(name, shape):
    if name == "blk.0.time_mix_output.weight":
        return Q.Q8_0
    if name == "output.weight":
        return Q.Q4_0
    if len(shape) == 1 or "lerp_fused" in name:
        return Q.F32
    kind = name.split(".")[-2]
    if kind in {"time_mix_a1", "time_mix_a2", "time_mix_v1", "time_mix_v2", "time_mix_g1", "time_mix_g2"}:
        return Q.BF16
    if kind in {"time_mix_w1", "time_mix_w2"}:
        return Q.F32
    if kind in {"token_embd", "channel_mix_key", "channel_mix_value", "time_mix_key",
                "time_mix_value", "time_mix_output", "time_mix_receptance"}:
        return Q.Q4_0
    raise ValueError(f"Unsupported RWKV7 matrix in Q4_0 layout: {name}")


def pack_rows(x, qtype, native):
    if native is None:
        return gguf.quants.quantize(x, qtype)
    shape = gguf.quant_shape_to_byte_shape(x.shape, qtype)
    packed = np.empty(shape, dtype=np.uint8)
    size = native(int(qtype), x.ctypes.data, packed.ctypes.data, 0, len(x), x.shape[-1], None)
    if size != packed.nbytes:
        raise RuntimeError(f"{qtype.name} quantizer wrote {size} bytes, expected {packed.nbytes}")
    return packed


def normalized(x):
    mean = x.mean(axis=1, keepdims=True)
    sigma = np.sqrt(((x - mean) ** 2).mean(axis=1, keepdims=True) + 1e-5)
    return (x - mean) / sigma, mean, sigma


def protected_channels(embedding, gain, native=None):
    """Measure each column's share of input LayerNorm error on deterministic vocabulary rows."""
    if gain.shape != (embedding.shape[1],):
        raise ValueError("Input LayerNorm gain must match the embedding width")
    indices = np.linspace(0, len(embedding) - 1, min(256, len(embedding)), dtype=np.int64)
    x = embedding.index_select(0, torch.from_numpy(indices)).float().contiguous().numpy()
    q = pack_rows(x, Q.Q4_0, native)
    y = gguf.quants.dequantize(q, Q.Q4_0)
    error = ((normalized(x)[0] - normalized(y)[0]) * gain) ** 2
    score = error.sum(axis=0, dtype=np.float64)
    if not np.isfinite(score).all():
        raise ValueError("Non-finite sampled embedding or input LayerNorm gain")
    total = score.sum()
    if not total:
        return []
    selected = np.flatnonzero(score >= 0.05 * total)
    return selected.tolist() if score[selected].sum() >= 0.5 * total else []


def fit_block(block, src, columns, targets, penalty):
    # All protected columns in a GGML block share one FP16 scale. Search proposals
    # from each column, scoring them jointly in batches of at most 16 per row.
    levels = np.array([-8, -7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7], dtype=np.float32)
    previous = block[:, :2].copy().view(np.float16).astype(np.float32)
    best = np.full(len(src), np.inf)
    rows = np.arange(len(src))
    desired = src.copy()
    desired[:, columns] = targets
    for pos in range(len(columns)):
        scales = targets[:, pos:pos + 1] / levels
        if pos == 0:
            scales = np.column_stack((previous, scales))
        with np.errstate(over="ignore"):
            scales = scales.astype(np.float16).astype(np.float32)
        valid = (scales != 0) & np.isfinite(scales)
        scales = np.where(valid, scales, 0)
        inverse = np.divide(1, scales, where=valid, out=np.zeros_like(scales))
        codes = np.rint(desired[:, None, :] * inverse[:, :, None]).clip(-8, 7)
        delta = codes * scales[:, :, None] - desired[:, None, :]
        error = np.where(valid, (delta ** 2 * penalty).sum(axis=2), np.inf)
        idx = error.argmin(axis=1)
        loss = error[rows, idx]
        take = loss < best
        chosen = codes[rows[take], idx[take]].astype(np.int8) + 8
        block[take, :2] = scales[rows[take], idx[take]].astype(np.float16).reshape(-1, 1).view(np.uint8)
        block[take, 2:] = chosen[:, :16] | (chosen[:, 16:] << 4)
        best[take] = loss[take]


def protect_rows(x, packed, gain, channels):
    if not channels:
        return packed
    blocks = packed.copy().reshape(len(x), -1, 18)
    weights = gain ** 2
    reference = normalized(x)[0]
    best = packed.copy()
    y = gguf.quants.dequantize(packed, Q.Q4_0)
    z, mean, sigma = normalized(y)
    best_loss = ((z - reference) ** 2 * weights).sum(axis=1)
    groups = {}
    for j in channels:
        groups.setdefault(j // 32, []).append(j)
    for _ in range(5):
        for b, indices in groups.items():
            span = slice(b * 32, (b + 1) * 32)
            targets = mean + sigma * reference[:, indices]
            fit_block(blocks[:, b], x[:, span], [j % 32 for j in indices], targets,
                      weights[span] + weights.mean() * 0.01)
        candidate = blocks.reshape(packed.shape)
        z, mean, sigma = normalized(gguf.quants.dequantize(candidate, Q.Q4_0))
        loss = ((z - reference) ** 2 * weights).sum(axis=1)
        take = loss < best_loss
        best[take] = candidate[take]
        best_loss[take] = loss[take]
    return best


class CheckpointPages:
    """Release consumed clean pages belonging to this mapped PTH on Linux."""
    def __init__(self, path):
        self.ranges = []
        if not sys.platform.startswith("linux") or not hasattr(mmap, "MADV_DONTNEED"):
            return
        maps = Path("/proc/self/maps")
        if not maps.is_file():
            return
        stat = path.stat()
        device = (os.major(stat.st_dev), os.minor(stat.st_dev))
        for line in maps.read_text().splitlines():
            address, _, _, dev, inode, *_ = line.split(maxsplit=5)
            if int(inode) == stat.st_ino and tuple(int(n, 16) for n in dev.split(":")) == device:
                self.ranges.append(tuple(int(n, 16) for n in address.split("-")))
        self.advise = ctypes.CDLL(None).madvise
        self.advise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]

    def release(self, view):
        if not self.ranges or not view.is_contiguous():
            return
        page = mmap.PAGESIZE
        addr = view.data_ptr()
        lo = (addr + page - 1) // page * page
        hi = (addr + view.numel() * view.element_size()) // page * page
        if hi > lo and any(left <= lo and hi <= right for left, right in self.ranges):
            self.advise(lo, hi - lo, mmap.MADV_DONTNEED)


def tensor_order(name):
    parts = name.split(".")
    return (int(parts[1]) if parts[0] == "blk" else -1, name)


def write_q4(model):
    writer = model.gguf_writer
    tensors = {}
    for key, tensor in model.get_tensors():
        layer = next((int(v) for v in key.split(".") if v.isdecimal()), None)
        for name, view in model.modify_tensors(tensor, key, layer):
            if name in tensors:
                raise ValueError(f"Duplicate tensor {name}")
            tensors[name] = view
    for name in sorted(tensors, key=tensor_order):
        view = tensors[name]
        kind = tensor_type(name, view.shape)
        block, width = gguf.GGML_QUANT_SIZES[kind]
        if view.shape[-1] % block:
            raise ValueError(f"{name}: last dimension must be divisible by {block} for {kind.name}")
        writer.add_tensor_info(name, tuple(view.shape), np.dtype(np.float32),
                               view.numel() // block * width, raw_dtype=kind)
    model.prepare_metadata(vocab_only=False)
    destination = model.fname_out
    if writer.dry_run:
        writer.path = destination
        writer.print_plan()
        return
    inputs = {model.model_path.resolve(), model.vocab_path.resolve()}
    outputs = writer.format_shard_names(destination)
    if any(path.resolve() in inputs for path in outputs):
        raise ValueError("GGUF output overlaps an input")
    gain = model.state_dict["blocks.0.ln0.weight"].float().reshape(-1).numpy()
    channels = protected_channels(tensors["token_embd.weight"], gain, model.native_quantizer)
    logger.info("Protected embedding channels: %s", channels)
    rows = model.chunk_rows or 256
    pages = CheckpointPages(model.model_path)
    swap = model.is_big_endian != (sys.byteorder == "big")
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".rwkv-gguf-") as directory:
        staged = Path(directory) / destination.name
        try:
            writer.write_header_to_file(path=staged)
            writer.write_kv_data_to_file()
            writer.write_ti_data_to_file()
            for stream, shard in zip(writer.fout, writer.tensors):
                writer.write_padding(stream, stream.tell())
                for name, info in shard.items():
                    tensor = tensors[name]
                    start = stream.tell()
                    for offset in range(0, len(tensor), rows):
                        part = tensor[offset:offset + rows]
                        if info.dtype == Q.BF16:
                            data = part.to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
                        elif info.dtype == Q.F32:
                            data = part.float().contiguous().numpy()
                        else:
                            x = part.float().contiguous().numpy()
                            data = pack_rows(x, info.dtype, model.native_quantizer)
                            if name == "token_embd.weight":
                                data = protect_rows(x, data, gain, channels)
                        if swap:
                            if info.dtype in (Q.BF16, Q.F32):
                                data = data.byteswap()
                            else:
                                blocks = data.reshape(-1, gguf.GGML_QUANT_SIZES[info.dtype][1])
                                blocks[:, :2] = blocks[:, 1::-1].copy()
                        stream.write(memoryview(data).cast("B"))
                        pages.release(part)
                    if stream.tell() - start != info.nbytes:
                        raise ValueError(f"Incomplete tensor: {name}")
                    writer.write_padding(stream, info.nbytes)
                    if tensor.ndim == 2 and not tensor.is_contiguous():
                        pages.release(tensor.T)
        finally:
            writer.close()
        for temp, final in zip(writer.format_shard_names(staged), outputs):
            os.replace(temp, final)
