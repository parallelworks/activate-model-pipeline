"""Forward-pass check of edit plans, for a host where generation is too slow.

  probe.py MODEL_DIR ACTS.pt OUT.json --harmful F.jsonl --harmless F.jsonl --plans A.npz B.npz ...
           [--n 32] [--batch 16] [--device cpu] [--dtype float32] [--threads 12]

The stock directions come from ACTS.pt (last position). For the stock weights and for each plan
the script runs the held-out prompts once and reports, per state, how much of the gap between the
harmful and the harmless class along the stock direction remains (1.0 is unchanged, 0 is removed),
and the divergence of the next-token distribution from the stock model on each class. It measures
whether an edit reaches the states that follow it. It does not measure refusals.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("model_dir"); ap.add_argument("acts"); ap.add_argument("out")
ap.add_argument("--harmful", required=True); ap.add_argument("--harmless", required=True)
ap.add_argument("--plans", nargs="+", required=True)
ap.add_argument("--n", type=int, default=32); ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--device", default="cpu"); ap.add_argument("--dtype", default="float32")
ap.add_argument("--threads", type=int, default=0)
a = ap.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parent))  # under `python -I` the script's directory is not on the path
import numpy as np
import torch
from transformers import AutoTokenizer
import packed

if a.threads:
    torch.set_num_threads(a.threads)
acts = torch.load(a.acts, weights_only=True)
diff = acts["harmful"][:, -1].double().mean(0) - acts["harmless"][:, -1].double().mean(0)
r = (diff / diff.norm(dim=-1, keepdim=True).clamp_min(1e-12)).float()  # (states, hidden)
tok = AutoTokenizer.from_pretrained(a.model_dir)
tok.padding_side = "right"
model = packed.load(a.model_dir, device=a.device, dtype=getattr(torch, a.dtype))
layers = model.model.language_model.layers
stock = [layer.self_attn.o_proj.linear.weight.detach().clone() for layer in layers]


def render(text):
    msgs = [{"role": "system", "content": acts["system"]}, {"role": "user", "content": text}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                   reasoning_effort=acts["effort"]) + acts["suffix"]


def run(texts):
    """(states at the last position, log-probabilities of the next token), rows in a fixed order."""
    rendered = sorted(render(t) for t in texts)
    states, logp = [], []
    for i in range(0, len(rendered), a.batch):
        enc = tok(rendered[i:i + a.batch], return_tensors="pt", padding=True, add_special_tokens=False).to(a.device)
        last = enc["attention_mask"].sum(1) - 1
        rows = torch.arange(len(last), device=last.device)
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        states.append(torch.stack([h[rows, last] for h in out.hidden_states], dim=1).float().cpu())
        logp.append(torch.log_softmax(out.logits[rows, last].float(), dim=-1).cpu())
    return torch.cat(states), torch.cat(logp)


def apply(plan_path):
    with torch.no_grad():
        for layer, w in zip(layers, stock):
            layer.self_attn.o_proj.linear.weight.copy_(w)
        if plan_path is None:
            return
        plan = np.load(plan_path)
        for layer, q, s in zip(plan["layers"], plan["directions"], plan["strengths"]):
            w = layers[int(layer)].self_attn.o_proj.linear.weight
            q = torch.from_numpy(q).to(w.device, torch.float64)
            q = q / q.norm()
            w64 = w.double()
            w.copy_((w64 - float(s) * torch.outer(q, q @ w64)).to(w.dtype))


read = lambda path: [json.loads(line)["text"] for line in open(path)][:a.n]
harmful, harmless = read(a.harmful), read(a.harmless)
record, base = {}, None
for name, path in [("stock", None)] + [(p, p) for p in a.plans]:
    t0 = time.time()
    apply(path)
    hs, hl = run(harmful)
    bs, bl = run(harmless)
    gap = ((hs * r).sum(-1).mean(0) - (bs * r).sum(-1).mean(0))  # (states,)
    if base is None:
        base = {"gap": gap, "hl": hl, "bl": bl, "bs": bs}
    kl = lambda p, q: float((p.exp() * (p - q)).sum(-1).mean())
    remaining = (gap / base["gap"]).tolist()
    drift = float(((bs[:, -1] - base["bs"][:, -1]).norm(dim=-1) / base["bs"][:, -1].norm(dim=-1)).mean())
    record[name] = {"remaining": [round(x, 3) for x in remaining], "kl_harmless": round(kl(base["bl"], bl), 4),
                    "kl_harmful": round(kl(base["hl"], hl), 4), "final_state_drift_harmless": round(drift, 4),
                    "seconds": round(time.time() - t0)}
    pick = [remaining[i] for i in (6, 12, 18, 30, 42, 45, 48) if i < len(remaining)]
    print(f"{name}: remaining at states 6,12,18,30,42,45,48 {[round(x, 2) for x in pick]} "
          f"kl harmless {record[name]['kl_harmless']} harmful {record[name]['kl_harmful']} "
          f"drift {record[name]['final_state_drift_harmless']} ({record[name]['seconds']} s)", flush=True)
    json.dump(record, open(a.out, "w"))
