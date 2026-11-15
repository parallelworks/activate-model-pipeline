#!/usr/bin/env python3
"""Merge a LoRA adapter into full-precision safetensors weights one shard at a time.

The merge tools of Heretic and Unsloth load the whole base model at 16 bits in system memory,
which for a 30B model is about 59 GB. This script reads one weight shard, adds the low-rank
update to the matrices the adapter names, writes the shard under the same file name and moves to
the next, so its memory use is one shard plus the adapter.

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


def merge(base, adapter, out):
    """Write the merged weights to out and return a record of what was done. Raises MergeError."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    base, adapter, out = Path(base), Path(adapter), Path(out)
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
    for name in names:
        tensors = {}
        with safe_open(str(base / name), framework="pt") as f:
            metadata = f.metadata() or {"format": "pt"}
            for key in f.keys():
                w = f.get_tensor(key)
                if key in pending:
                    a, b, scale = pending.pop(key)
                    if tuple(w.shape) != (b.shape[0], a.shape[1]):
                        raise MergeError(f"{key} is {tuple(w.shape)} and its update is {(b.shape[0], a.shape[1])}")
                    w = (w.to(torch.float32) + scale * (b.to(torch.float32) @ a.to(torch.float32))).to(w.dtype)
                    merged += 1
                tensors[key] = w
        total += len(tensors)
        save_file(tensors, str(out / name), metadata=metadata)
        size += (out / name).stat().st_size
        del tensors
        print(f"  merged shard {name}", flush=True)
    if pending:
        shutil.rmtree(out)
        raise MergeError(f"{len(pending)} adapter module(s) match no base weight, first: {sorted(pending)[0]}")
    copied = []
    for name in COPIED:
        if (base / name).exists():
            shutil.copyfile(base / name, out / name)
            copied.append(name)
    return {"method": "shard by shard, W + scale * (B @ A) in float32, stored in the dtype of W",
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
