# Layout-only regression test. No tensor contents are copied or evaluated.
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def test_layout(exe, source, root):
    mapping = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    config = json.loads((source / "config.json").read_text())
    config["context_length"] = 32768
    tensors = {}
    for name in set(mapping.values()):
        with (source / name).open("rb") as fp:
            length, = struct.unpack("<Q", fp.read(8))
            tensors.update(json.loads(fp.read(length)))
    tensors.pop("__metadata__", None)
    groups = [dict(), dict()]
    for i, (key, desc) in enumerate(sorted(tensors.items())):
        groups[i % 2][key] = desc

    def write_shard(name, data):
        pos = 0
        for desc in data.values():
            start, end = desc["data_offsets"]
            desc["data_offsets"] = [pos, pos + end - start]
            pos += end - start
        header = json.dumps(data).encode()
        with (root / name).open("wb") as fp:
            fp.write(struct.pack("<Q", len(header)))
            fp.write(header)
            fp.truncate(8 + len(header) + pos)

    def check(label, ok=False):
        (root / "config.json").write_text(json.dumps(config, sort_keys=True))
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
        result = subprocess.run([exe, root], capture_output=True)
        if result.returncode != (0 if ok else 1):
            raise AssertionError((label, result.returncode, result.stderr))
        print("passed:", label)

    mapping = {}
    for name, group in zip(["first.safetensors", "second.safetensors"], groups):
        write_shard(name, group)
        mapping.update(dict.fromkeys(group, name))
    check("renamed bundle, changed context and two shards", True)
    key = next(iter(groups[0]))
    for bad in ("../first.safetensors", "/first.safetensors", "missing.safetensors", "second.safetensors"):
        mapping[key] = bad
        check("bad index " + bad)
    mapping[key] = "first.safetensors"
    for k, value in [("num_hidden_layers", 28), ("vocab_size", 32768), ("mtp_depth", 1)]:
        old = config[k]
        config[k] = value
        check(k)
        config[k] = old
    config["quantization"]["bits"] = 4
    check("W4")
    config["quantization"]["bits"] = 6
    rogue = root / "additional.safetensors"
    rogue.symlink_to(root / "second.safetensors")
    check("symlink")
    rogue.unlink()
    entry = groups[0][key]
    entry["shape"][0] += 1
    write_shard("first.safetensors", groups[0])
    check("wrong tensor shape")
    entry["shape"][0] -= 1
    entry["dtype"] = "F64"
    write_shard("first.safetensors", groups[0])
    check("wrong dtype")
    (root / "first.safetensors").write_bytes(b"bad")
    check("truncated")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test_layout(sys.argv[1], Path(sys.argv[2]), Path(tmp))

