"""Remove directions from the attention output weights of an Inkling 2 loop checkpoint.

The attention output projection of each layer is stored at 16 bits (bfloat16), so an edit to it is
written back without the rounding a 4-bit or 8-bit tensor would add. For a unit direction r and a
strength s the edited weight is W - s * r (r^T W), which removes the share s of what the projection
writes along r. Every other tensor is left byte for byte as published.

  edit.py checkpoint STOCK.safetensors OUT.safetensors PLAN.npz
      copy the checkpoint and overwrite the edited tensors in the copy
  edit.py gguf STOCK.safetensors STOCK.gguf OUT.gguf PLAN.npz [--in-place]
      the same edit on a GGUF made from the stock checkpoint, with the edited tensors requantized
      to the type they already have; --in-place repatches an existing OUT.gguf
  edit.py check-gguf STOCK.safetensors STOCK.gguf
      requantize the stock tensors and compare them with the bytes in the GGUF
  edit.py merge BASE.safetensors ADAPTER.safetensors OUT.safetensors
      copy the checkpoint and add a low-rank adapter to the attention weights it names. The adapter
      holds `<checkpoint key>.lora_A` (rank, in) and `<checkpoint key>.lora_B` (out, rank) in
      float32 and the metadata value `scale`; the merged weight is W + scale * B A
  edit.py sync CHECKPOINT.safetensors STOCK.gguf OUT.gguf [--in-place]
      write the attention query, key, value and output weights of a checkpoint into a GGUF made
      from the stock checkpoint, each requantized to the type it already has

PLAN.npz holds `layers` (n), `directions` (n, hidden) and `strengths` (n). A layer may appear more
than once; its rows are applied in order. The module needs numpy, and gguf for the GGUF commands.
"""
import json
import shutil
import struct
import sys

import numpy as np

CHECKPOINT_NAME = "model.llm.layers.{}.attn.wo_ud.weight"
GGUF_NAME = "blk.{}.attn_output.weight"
# checkpoint tensor -> GGUF tensor, for the attention weights the merge and the sync commands handle
ATTENTION = {"wq_du": "attn_q", "wk_dv": "attn_k", "wv_dv": "attn_v", "wo_ud": "attn_output"}
ATTENTION_KEY = "model.llm.layers.{}.attn.{}.weight"


def read_header(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n)), 8 + n


def bf16_to_f32(raw):
    """bfloat16 bit patterns (uint16) as float32. A bfloat16 is the upper half of a float32."""
    return (raw.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x):
    """float32 rounded to the nearest bfloat16, ties to even, as bit patterns (uint16)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + (np.uint32(0x7FFF) + ((u >> 16) & 1))) >> 16).astype(np.uint16)


def read_tensor(path, key, header=None, start=None):
    """One BF16 or F32 tensor of a safetensors file as float32, with the file offset of its bytes."""
    if header is None:
        header, start = read_header(path)
    entry = header[key]
    begin, end = entry["data_offsets"]
    with open(path, "rb") as f:
        f.seek(start + begin)
        raw = f.read(end - begin)
    if entry["dtype"] == "BF16":
        values = bf16_to_f32(np.frombuffer(raw, dtype="<u2"))
    elif entry["dtype"] == "F32":
        values = np.frombuffer(raw, dtype="<f4")
    else:
        raise SystemExit(f"{key}: dtype {entry['dtype']}, expected BF16 or F32")
    return values.reshape(entry["shape"]), start + begin


def read_weight(path, layer):
    """The attention output weight of one layer as float32, with the file offset of its bytes."""
    header, start = read_header(path)
    key = CHECKPOINT_NAME.format(layer)
    if header[key]["dtype"] != "BF16":
        raise SystemExit(f"layer {layer}: attention output weight is {header[key]['dtype']}, expected BF16")
    return read_tensor(path, key, header, start)


def ablate(weight, direction, strength):
    """W - s * r (r^T W) in float64, returned as float32."""
    r = np.asarray(direction, dtype=np.float64)
    r = r / np.linalg.norm(r)
    w = weight.astype(np.float64)
    return (w - strength * np.outer(r, r @ w)).astype(np.float32)


def read_plan(path):
    plan = np.load(path)
    rows = {}
    for layer, direction, strength in zip(plan["layers"], plan["directions"], plan["strengths"]):
        rows.setdefault(int(layer), []).append((direction, float(strength)))
    return rows


def edited(stock, plan):
    """(layer, edited float32 weight, checkpoint offset, relative change) for each layer of a plan."""
    for layer, rows in sorted(plan.items()):
        weight, offset = read_weight(stock, layer)
        new = weight
        for direction, strength in rows:
            new = ablate(new, direction, strength)
        change = float(np.linalg.norm(new - weight) / np.linalg.norm(weight))
        yield layer, new, offset, change


def write_checkpoint(stock, out, plan_path):
    shutil.copyfile(stock, out)
    report = []
    with open(out, "r+b") as f:
        for layer, new, offset, change in edited(stock, read_plan(plan_path)):
            f.seek(offset)
            f.write(f32_to_bf16(new).astype("<u2").tobytes())
            report.append({"layer": layer, "relative_change": round(change, 5)})
    return report


def gguf_tensors(path):
    from gguf import GGUFReader
    return {t.name: t for t in GGUFReader(path).tensors}


def quantized(weight, tensor_type):
    from gguf import quants
    return np.ascontiguousarray(quants.quantize(weight, tensor_type)).tobytes()


def write_gguf(stock, stock_gguf, out_gguf, plan_path, in_place=False):
    """Patch the planned layers and restore every other layer's attention output tensor from the
    stock GGUF, so a file patched before carries only the current plan."""
    plan = read_plan(plan_path)
    tensors = gguf_tensors(stock_gguf)
    if not in_place:
        shutil.copyfile(stock_gguf, out_gguf)
    report = []
    layers = sorted(int(n.split(".")[1]) for n in tensors if n == GGUF_NAME.format(n.split(".")[1]))
    with open(out_gguf, "r+b") as f, open(stock_gguf, "rb") as src:
        new_by_layer = {layer: (new, change) for layer, new, _, change in edited(stock, plan)}
        if in_place:  # a file synced from a checkpoint before also carries other attention tensors
            for layer in layers:
                for gguf_name in ("attn_q", "attn_k", "attn_v"):
                    t = tensors[f"blk.{layer}.{gguf_name}.weight"]
                    src.seek(int(t.data_offset))
                    f.seek(int(t.data_offset))
                    f.write(src.read(int(t.n_bytes)))
        for layer in layers:
            t = tensors[GGUF_NAME.format(layer)]
            if layer in new_by_layer:
                new, change = new_by_layer[layer]
                data = quantized(new, t.tensor_type)
                report.append({"layer": layer, "relative_change": round(change, 5), "type": t.tensor_type.name})
            else:
                src.seek(int(t.data_offset))
                data = src.read(int(t.n_bytes))
            if len(data) != int(t.n_bytes):
                raise SystemExit(f"layer {layer}: {len(data)} bytes for a tensor of {int(t.n_bytes)}")
            f.seek(int(t.data_offset))
            f.write(data)
    return report


def check_gguf(stock, stock_gguf):
    tensors = gguf_tensors(stock_gguf)
    header, _ = read_header(stock)
    layers = sorted(int(k.split(".")[3]) for k in header if k == CHECKPOINT_NAME.format(k.split(".")[3] if k.count(".") > 3 else ""))
    report = []
    with open(stock_gguf, "rb") as f:
        for layer in layers:
            t = tensors[GGUF_NAME.format(layer)]
            weight, _ = read_weight(stock, layer)
            if list(weight.shape) != [int(d) for d in reversed(t.shape)]:
                raise SystemExit(f"layer {layer}: checkpoint shape {weight.shape}, GGUF shape {list(t.shape)}")
            f.seek(int(t.data_offset))
            have = f.read(int(t.n_bytes))
            mine = quantized(weight, t.tensor_type)
            same = sum(a == b for a, b in zip(have, mine)) if have != mine else len(have)
            report.append({"layer": layer, "type": t.tensor_type.name, "identical": have == mine,
                           "bytes_equal": round(same / len(have), 6)})
    return report


def merge_adapter(base, adapter, out):
    """Copy the checkpoint and add scale * B A to each weight the adapter names."""
    a_header, a_start = read_header(adapter)
    scale = float(a_header.get("__metadata__", {}).get("scale", 1.0))
    keys = sorted(k[:-len(".lora_A")] for k in a_header if k.endswith(".lora_A"))
    header, start = read_header(base)
    for key in keys:
        if key not in header or header[key]["dtype"] != "BF16":
            raise SystemExit(f"{key}: not a BF16 tensor of the checkpoint")
    shutil.copyfile(base, out)
    report = []
    with open(out, "r+b") as f:
        for key in keys:
            weight, offset = read_tensor(base, key, header, start)
            a, _ = read_tensor(adapter, key + ".lora_A", a_header, a_start)
            b, _ = read_tensor(adapter, key + ".lora_B", a_header, a_start)
            delta = scale * (b.astype(np.float64) @ a.astype(np.float64))
            if delta.shape != weight.shape:
                raise SystemExit(f"{key}: adapter shape {delta.shape}, weight shape {weight.shape}")
            new = (weight.astype(np.float64) + delta).astype(np.float32)
            f.seek(offset)
            f.write(f32_to_bf16(new).astype("<u2").tobytes())
            report.append({"key": key, "relative_change": round(float(np.linalg.norm(delta) / np.linalg.norm(weight)), 5)})
    return {"scale": scale, "tensors": len(report), "merged": report}


def sync_gguf(checkpoint, stock_gguf, out_gguf, in_place=False):
    """Write the attention weights of a checkpoint into a copy of the stock GGUF."""
    tensors = gguf_tensors(stock_gguf)
    header, start = read_header(checkpoint)
    if not in_place:
        shutil.copyfile(stock_gguf, out_gguf)
    changed, total = [], 0
    with open(out_gguf, "r+b") as f, open(stock_gguf, "rb") as src:
        layer = 0
        while ATTENTION_KEY.format(layer, "wo_ud") in header:
            for name, gguf_name in ATTENTION.items():
                t = tensors[f"blk.{layer}.{gguf_name}.weight"]
                weight, _ = read_tensor(checkpoint, ATTENTION_KEY.format(layer, name), header, start)
                if list(weight.shape) != [int(d) for d in reversed(t.shape)]:
                    raise SystemExit(f"layer {layer} {name}: checkpoint shape {weight.shape}, GGUF shape {list(t.shape)}")
                data = quantized(weight, t.tensor_type)
                if len(data) != int(t.n_bytes):
                    raise SystemExit(f"layer {layer} {name}: {len(data)} bytes for a tensor of {int(t.n_bytes)}")
                src.seek(int(t.data_offset))
                if src.read(int(t.n_bytes)) != data:
                    changed.append(f"blk.{layer}.{gguf_name}.weight")
                f.seek(int(t.data_offset))
                f.write(data)
                total += 1
            layer += 1
    return {"layers": layer, "tensors_written": total, "differ_from_stock": len(changed), "changed": changed}


def main(argv):
    if len(argv) >= 5 and argv[1] == "checkpoint":
        report = write_checkpoint(argv[2], argv[3], argv[4])
    elif len(argv) >= 6 and argv[1] == "gguf":
        report = write_gguf(argv[2], argv[3], argv[4], argv[5], in_place="--in-place" in argv[6:])
    elif len(argv) == 4 and argv[1] == "check-gguf":
        report = check_gguf(argv[2], argv[3])
    elif len(argv) == 5 and argv[1] == "merge":
        report = merge_adapter(argv[2], argv[3], argv[4])
    elif len(argv) >= 5 and argv[1] == "sync":
        report = sync_gguf(argv[2], argv[3], argv[4], in_place="--in-place" in argv[5:])
    else:
        raise SystemExit(__doc__)
    print(json.dumps(report))


if __name__ == "__main__":
    main(sys.argv)
