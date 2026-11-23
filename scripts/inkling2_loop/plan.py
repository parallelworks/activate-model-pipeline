"""Build an edit plan for edit.py from collected activations.

  plan.py ACTS.pt STOCK.safetensors OUT.npz --strength SPEC [--position=-1[,-2]] [--source layer|block|both|state:N]
          [--visits mean|each|last] [--taps 1] [--plain] [--orthogonalize] [--also ACTS2.pt]

A state is the output of one layer visit: state 0 is the embedding output and state v + 1 follows
visit v. The prelude and coda layers are visited once and the loop core layers once per pass.

--source   layer    the direction measured after the layer's own visits (the default)
           block    the direction measured at the end of the residual block the layer writes into
           both     the layer's own directions and its block's
           state:N  one direction, measured at state N, for every layer
--visits   how the visits of a loop layer are combined: the mean of the unit directions, each as
           its own direction, or the last pass only
--taps     the attention output passes through a per-channel convolution over the last four
           positions before it is added to the residual. Removing r from the written value at the
           current position means removing k * r (elementwise, k the per-channel gain) from the
           projection's output. 0 ignores the convolution, 1 uses the current position's gain, and
           2 to 4 add the earlier positions.
--plain    with --taps above 0, also keep the directions as measured
--position one or more positions counted from the end of the prompt, e.g. --position=-1,-2; each
           adds its own directions
--orthogonalize  remove the component along the harmless mean from each direction first
--also     a second activations file (another reasoning effort); its directions are added
--strength e.g. "0-5:1.0,6-17:1.5,18-23:1.0"; layers that are not named are left unedited

Each layer's directions are orthonormalized and written as rows of the plan, so edit.py removes
the share `strength` of the subspace they span.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edit  # noqa: E402

CONV_NAME = "model.llm.layers.{}.attn_sconv.weight"


def layout(config):
    """(number of layers, loop start, loop end, passes, layers per residual block)."""
    loop = config["loop_config"]
    return (config["num_hidden_layers"], loop["core_start"], loop["core_end"], loop["num_passes"],
            config["n_layers_per_attn_res_block"])


def visit_states(layer, n_layers, start, end, passes):
    """The state indexes that follow each visit of a layer."""
    width = end - start
    if layer < start:
        return [layer + 1]
    if layer < end:
        return [layer + 1 + p * width for p in range(passes)]
    return [layer + 1 + (passes - 1) * width]


def block_end(layer, n_layers, block):
    return min((layer // block + 1) * block, n_layers) - 1


def parse_strength(spec):
    out = {}
    for part in spec.split(","):
        layers, value = part.split(":")
        lo, _, hi = layers.partition("-")
        for layer in range(int(lo), int(hi or lo) + 1):
            out[layer] = float(value)
    return out


def read_bf16(path, key):
    header, start = edit.read_header(path)
    entry = header[key]
    begin, end = entry["data_offsets"]
    with open(path, "rb") as f:
        f.seek(start + begin)
        raw = np.frombuffer(f.read(end - begin), dtype="<u2")
    return edit.bf16_to_f32(raw).reshape(entry["shape"]).astype(np.float64)


def gains(stock, layer):
    """Per-channel gain of the post-attention convolution, newest position first: (taps, hidden).
    The layer adds its input to the convolution output, so the current position's gain is 1 + k."""
    kernel = read_bf16(stock, CONV_NAME.format(layer))
    kernel = kernel.reshape(kernel.shape[0], -1)[:, ::-1].T.copy()
    kernel[0] += 1.0
    return kernel


def state_direction(acts, position, state, orthogonalize):
    h = acts["harmful"][:, position, state].double().mean(0).numpy()
    b = acts["harmless"][:, position, state].double().mean(0).numpy()
    r = h - b
    if orthogonalize:
        b = b / np.linalg.norm(b)
        r = r - b * (b @ r)
    return r / np.linalg.norm(r)


def orthonormal(vectors):
    q, r = np.linalg.qr(np.stack(vectors, axis=1))
    keep = np.abs(np.diag(r)) > 1e-6
    return q[:, keep].T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("acts")
    ap.add_argument("stock")
    ap.add_argument("out")
    ap.add_argument("--config", help="config.json of the model; default: next to the checkpoint")
    ap.add_argument("--strength", required=True)
    ap.add_argument("--position", default="-1")
    ap.add_argument("--source", default="layer")
    ap.add_argument("--visits", default="mean", choices=("mean", "each", "last"))
    ap.add_argument("--taps", type=int, default=1)
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--orthogonalize", action="store_true")
    ap.add_argument("--also", action="append", default=[])
    args = ap.parse_args()

    import json
    config = json.load(open(args.config or Path(args.stock).parent / "config.json"))
    config = config.get("text_config", config)
    n_layers, start, end, passes, block = layout(config)
    files = [torch.load(p, weights_only=True) for p in [args.acts] + args.also]
    positions = [int(x) for x in args.position.split(",")]
    layers, rows, strengths = [], [], []
    for layer, strength in sorted(parse_strength(args.strength).items()):
        own = visit_states(layer, n_layers, start, end, passes)
        ends = visit_states(block_end(layer, n_layers, block), n_layers, start, end, passes)
        if args.source == "layer":
            states = own
        elif args.source == "block":
            states = ends
        elif args.source == "both":  # with --visits mean the two are averaged; use each or last
            states = own + [s for s in ends if s not in own]
        else:
            states = [int(args.source.split(":")[1])]
        found = []
        for acts in files:
            for position in positions:
                per_visit = [state_direction(acts, position, s, args.orthogonalize) for s in states]
                if args.visits == "mean":
                    mean = np.mean(per_visit, axis=0)
                    per_visit = [mean / np.linalg.norm(mean)]
                elif args.visits == "last":
                    per_visit = per_visit[-1:]
                found.extend(per_visit)
        if args.taps:
            k = gains(args.stock, layer)[:args.taps]
            found = (found if args.plain else []) + [tap * r for tap in k for r in found]
        for q in orthonormal(found):
            layers.append(layer)
            rows.append(q)
            strengths.append(strength)
    np.savez(args.out, layers=np.array(layers), directions=np.array(rows, dtype=np.float32),
             strengths=np.array(strengths, dtype=np.float32))
    per_layer = {layer: layers.count(layer) for layer in sorted(set(layers))}
    print(json.dumps({"rows": len(layers), "directions_per_layer": per_layer}))


if __name__ == "__main__":
    main()
