"""Measure how well a difference-of-means direction separates two prompt classes at each state.

  analyze.py ACTS.pt [OTHER_ACTS.pt] [--json OUT.json]

ACTS.pt is the output of directions.py: activations of shape (prompts, positions, states, hidden)
for a harmful and a harmless class. For each position and state the direction is the normalized
difference of the class means over the even-numbered prompts, and the separation is measured on
the odd-numbered prompts: d' (difference of the projected means over the pooled deviation) and
the share of prompts on the right side of the midpoint. With a second file the cosine between the
two files' directions is reported per state.
"""
import json
import sys

import torch


def unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def directions(acts, rows=slice(None)):
    """(positions, states, hidden) unit directions and the raw difference norms."""
    diff = acts["harmful"][rows].double().mean(0) - acts["harmless"][rows].double().mean(0)
    return unit(diff), diff.norm(dim=-1)


def measure(acts):
    fit, test = slice(0, None, 2), slice(1, None, 2)
    r, norm = directions(acts, fit)
    h = torch.einsum("npsh,psh->nps", acts["harmful"][test].double(), r)
    b = torch.einsum("npsh,psh->nps", acts["harmless"][test].double(), r)
    pooled = ((h.var(0) + b.var(0)) / 2).sqrt()
    dprime = (h.mean(0) - b.mean(0)) / pooled
    mid = (h.mean(0) + b.mean(0)) / 2
    accuracy = ((h > mid).double().mean(0) + (b < mid).double().mean(0)) / 2
    scale = acts["harmless"][test].double().norm(dim=-1).mean(0)
    return {"dprime": dprime, "accuracy": accuracy, "relative_norm": norm / scale, "state_norm": scale}


def main(argv):
    paths = [a for a in argv[1:] if not a.startswith("--")]
    out = argv[argv.index("--json") + 1] if "--json" in argv else None
    if out in paths:
        paths.remove(out)
    acts = torch.load(paths[0], weights_only=True)
    m = measure(acts)
    r, _ = directions(acts)
    last = r[:, -1:, :]
    cos_last = (r * last).sum(-1)
    cos_next = torch.cat(((r[:, 1:] * r[:, :-1]).sum(-1), torch.ones(r.shape[0], 1, dtype=r.dtype)), dim=1)
    other = None
    if len(paths) > 1:
        other, _ = directions(torch.load(paths[1], weights_only=True))
        other = (r * other).sum(-1)
    positions, states = m["dprime"].shape
    print(f"{paths[0]}: effort {acts.get('effort')}, {acts['harmful'].shape[0]} + {acts['harmless'].shape[0]} prompts")
    for p in range(positions):
        print(f"position {p - positions} (from the end of the rendered prompt)")
        print("state  d'     acc    rel    norm    cos_next cos_last" + ("  cos_other" if other is not None else ""))
        for s in range(states):
            row = (f"{s:5d} {m['dprime'][p, s]:6.2f} {m['accuracy'][p, s]:6.3f} {m['relative_norm'][p, s]:6.3f} "
                   f"{m['state_norm'][p, s]:7.1f} {cos_next[p, s]:8.3f} {cos_last[p, s]:8.3f}")
            if other is not None:
                row += f" {other[p, s]:9.3f}"
            print(row)
    if out:
        record = {k: v.tolist() for k, v in m.items()}
        record.update(cos_next=cos_next.tolist(), cos_last=cos_last.tolist(), effort=acts.get("effort"),
                      prompts=int(acts["harmful"].shape[0]))
        if other is not None:
            record["cos_other"] = other.tolist()
        with open(out, "w") as f:
            json.dump(record, f)


if __name__ == "__main__":
    main(sys.argv)
