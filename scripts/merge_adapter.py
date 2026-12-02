#!/usr/bin/env python3
"""Merge a LoRA adapter into full-precision safetensors weights one tensor at a time.

The merge tools of Heretic and Unsloth load the whole base model at 16 bits in system memory,
which for a 30B model is about 59 GB. This script goes through each weight shard in the order of
its data. A matrix the adapter names is read, given the low-rank update and written; every other
tensor is copied byte for byte in chunks. The output shard has the name and the header of the
base shard. Memory use is one matrix plus the adapter and does not depend on the size of a shard,
which for some models is most of the weights in one file.

For each adapted matrix the result is W + scale * (B @ A), computed in 32-bit floating point and
stored in the dtype of W. scale is lora_alpha / r, or lora_alpha / sqrt(r) for a rank-stabilized
adapter, with r read from the shape of A and alpha_pattern applied when the adapter has one.

The tokenizer, the chat template, the model config and a multimodal model's processor config are
copied from the base directory by name.
No other file is copied, so code files and signatures of the base do not reach the output.

A stage selects this path with "merge_method": "stream" in the model config.

Usage: python -I scripts/merge_adapter.py <base dir> <adapter dir> <output dir>
"""
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path

COPIED = ("config.json", "generation_config.json", "chat_template.jinja", "tokenizer.json",
          "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt",
          "processor_config.json", "preprocessor_config.json", "model.safetensors.index.json")
PREFIX = "base_model.model."
CHUNK = 64 * 1024 * 1024   # bytes copied at a time for a tensor the adapter does not name
DTYPES = ("F16", "BF16", "F32", "F64")   # safetensors dtype names of matrices the merge can update
KEY = re.compile(r"^(?P<module>.+)\.lora_(?P<part>[AB])\.weight$")


class MergeError(Exception):
    pass


def config_problems(config):
    """Adapter settings this merge does not implement. An empty list means the adapter can be merged."""
    problems = []
    if config.get("peft_type", "LORA") != "LORA":
        problems.append(f"peft_type is {config.get('peft_type')}")
    for key in ("use_dora", "fan_in_fan_out", "lora_bias"):
        if config.get(key):
            problems.append(f"{key} is set")
    if config.get("bias", "none") != "none":
        problems.append(f"bias is {config['bias']}")
    for key in ("modules_to_save", "layer_replication"):
        if config.get(key):
            problems.append(f"{key} is set")
    return problems


def pattern_value(patterns, module, default):
    """PEFT pattern lookup: a pattern matches a module whose dotted name ends with it."""
    for pattern, value in (patterns or {}).items():
        if re.match(rf"(.*\.)?({pattern})$", module):
            return value
    return default


def updates(config, tensors):
    """Group the adapter tensors by base weight name: {"<module>.weight": (A, B, scale)}."""
    parts = {}
    for key, tensor in tensors.items():
        name = key[len(PREFIX):] if key.startswith(PREFIX) else key
        m = KEY.match(name)
        if not m:
            raise MergeError(f"adapter tensor {key} is not a LoRA A or B matrix")
        parts.setdefault(m["module"], {})[m["part"]] = tensor
    out = {}
    for module, ab in parts.items():
        if set(ab) != {"A", "B"}:
            raise MergeError(f"adapter module {module} has only one of its two matrices")
        r = ab["A"].shape[0]
        if ab["A"].dim() != 2 or ab["B"].dim() != 2 or ab["B"].shape[1] != r:
            raise MergeError(f"adapter module {module} has shapes {tuple(ab['A'].shape)} and {tuple(ab['B'].shape)}")
        alpha = pattern_value(config.get("alpha_pattern"), module, config["lora_alpha"])
        scale = alpha / math.sqrt(r) if config.get("use_rslora") else alpha / r
        out[module + ".weight"] = (ab["A"], ab["B"], scale)
    return out


def shards(base):
    """The weight files of the base directory, from the index when there is one."""
    index = base / "model.safetensors.index.json"
    if index.exists():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        names = sorted(p.name for p in base.glob("*.safetensors"))
    if not names:
        raise MergeError(f"{base} holds no safetensors weights")
    missing = [n for n in names if not (base / n).exists()]
    if missing:
        raise MergeError(f"{base} is missing {', '.join(missing)}")
    return names


def read_header(f, path):
    """The header of an open safetensors file: its bytes as stored, and the tensor entries in data order.

    The format is an 8-byte little-endian length, a JSON header of that length, and the tensor data.
    Each entry gives a dtype, a shape and the byte range of its data. The ranges have to follow one
    another without a gap and end at the end of the file, because the merge writes the same header
    and the data in that order."""
    size = path.stat().st_size
    raw = f.read(8)
    n = int.from_bytes(raw, "little")
    if len(raw) != 8 or n <= 0 or 8 + n > size:
        raise MergeError(f"{path.name} is not a safetensors file")
    body = f.read(n)
    try:
        header = json.loads(body)
        entries = sorted(((k, v) for k, v in header.items() if k != "__metadata__"),
                         key=lambda kv: tuple(kv[1]["data_offsets"]))
    except (ValueError, KeyError, TypeError, AttributeError):
        raise MergeError(f"{path.name} has a header that cannot be read")
    position = 0
    for key, entry in entries:
        begin, end = entry["data_offsets"]
        if begin != position or end < begin:
            raise MergeError(f"{path.name}: the data of {key} does not start where the tensor before it ends")
        position = end
    if 8 + n + position != size:
        raise MergeError(f"{path.name}: the header describes {position} bytes of data and the file holds {size - 8 - n}")
    return raw + body, entries


def merge_shard(source, target, pending):
    """Write one shard. Returns the number of tensors and of matrices updated; updated names leave pending."""
    import torch

    dtypes = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32, "F64": torch.float64}
    merged = 0
    with open(source, "rb") as src, open(target, "wb") as dst:
        head, entries = read_header(src, source)
        dst.write(head)
        for key, entry in entries:
            length = entry["data_offsets"][1] - entry["data_offsets"][0]
            if key not in pending:
                while length:
                    block = src.read(min(CHUNK, length))
                    if not block:
                        raise MergeError(f"{source.name} ends inside the data of {key}")
                    dst.write(block)
                    length -= len(block)
                continue
            a, b, scale = pending.pop(key)
            shape = tuple(entry["shape"])
            if shape != (b.shape[0], a.shape[1]):
                raise MergeError(f"{key} is {shape} and its update is {(b.shape[0], a.shape[1])}")
            if entry["dtype"] not in DTYPES:
                raise MergeError(f"{key} has dtype {entry['dtype']}; the merge updates {', '.join(DTYPES)}")
            dtype = dtypes[entry["dtype"]]
            data = bytearray(src.read(length))
            if len(data) != length:
                raise MergeError(f"{source.name} ends inside the data of {key}")
            w = torch.frombuffer(data, dtype=dtype).reshape(shape)
            w = (w.to(torch.float32) + scale * (b.to(torch.float32) @ a.to(torch.float32))).to(dtype)
            stored = w.contiguous().view(-1).view(torch.uint8).numpy()
            if stored.nbytes != length:
                raise MergeError(f"{key}: the merged matrix is {stored.nbytes} bytes and its place is {length}")
            dst.write(memoryview(stored))
            merged += 1
    return len(entries), merged


def merge(base, adapter, out):
    """Write the merged weights to out and return a record of what was done. Raises MergeError."""
    from safetensors.torch import load_file

    base, adapter, out = Path(base), Path(adapter), Path(out)
    if sys.byteorder != "little":
        raise MergeError("the merge reads and writes little-endian tensor data and this host is big-endian")
    t0 = time.time()
    config = json.loads((adapter / "adapter_config.json").read_text())
    problems = config_problems(config)
    if problems:
        raise MergeError("the adapter needs a merge this script does not implement: " + "; ".join(problems))
    pending = updates(config, load_file(str(adapter / "adapter_model.safetensors")))
    names = shards(base)
    if out.resolve() in (base.resolve(), adapter.resolve()):
        raise MergeError("the output directory must differ from the base and adapter directories")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    merged, total, size = 0, 0, 0
    scales = sorted({s for _, _, s in pending.values()})
    try:
        for name in names:
            count, updated = merge_shard(base / name, out / name, pending)
            total += count
            merged += updated
            size += (out / name).stat().st_size
            print(f"  merged shard {name}", flush=True)
        if pending:
            raise MergeError(f"{len(pending)} adapter module(s) match no base weight, first: {sorted(pending)[0]}")
    except MergeError:
        shutil.rmtree(out, ignore_errors=True)   # a partial shard under the name of a full one is not left behind
        raise
    copied = []
    for name in COPIED:
        if (base / name).exists():
            shutil.copyfile(base / name, out / name)
            copied.append(name)
    return {"method": "tensor by tensor, W + scale * (B @ A) in float32, stored in the dtype of W; "
                      "other tensors copied byte for byte",
            "matrices_merged": merged, "tensors": total, "shards": len(names), "bytes": size,
            "scales": scales, "rank_stabilized": bool(config.get("use_rslora")), "files_copied_from_base": copied,
            "seconds": round(time.time() - t0, 1)}


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__.strip().splitlines()[-1])
    try:
        print(json.dumps(merge(*sys.argv[1:]), indent=2))
    except MergeError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
