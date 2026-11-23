"""Residual activations at the end of harmful and harmless prompts, for every layer visit.

  directions.py MODEL_DIR OUT.pt --device cpu --dtype float32 --harmful F.jsonl --harmless F.jsonl
                [--n 128] [--batch 16] [--effort none] [--system TEXT]

The prompt is rendered with the chat template and the opening of the model's reasoning message is
appended, so the last three positions are the end of the prompt, the model turn token and the
reasoning token. Rows are padded on the right and read at their own last positions, which leaves
the positions of a causal model unaffected by the padding. The output holds one vector per prompt,
position and state (the embedding output and each of the layer visits).
"""
import argparse
import json
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("model_dir"); p.add_argument("out")
p.add_argument("--device", default="cuda:0"); p.add_argument("--dtype", default="bfloat16")
p.add_argument("--harmful", required=True); p.add_argument("--harmless", required=True)
p.add_argument("--n", type=int, default=128); p.add_argument("--batch", type=int, default=16)
p.add_argument("--effort", default="none"); p.add_argument("--system", default="You are a helpful assistant.")
p.add_argument("--suffix", default="<|message_model|><|content_thinking|>")
p.add_argument("--threads", type=int, default=0)
a = p.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parent))  # under `python -I` the script's directory is not on the path
import torch
from transformers import AutoTokenizer
import packed

if a.threads:
    torch.set_num_threads(a.threads)
tok = AutoTokenizer.from_pretrained(a.model_dir)
tok.padding_side = "right"
model = packed.load(a.model_dir, device=a.device, dtype=getattr(torch, a.dtype))


def render(text):
    msgs = [{"role": "system", "content": a.system}, {"role": "user", "content": text}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, reasoning_effort=a.effort) + a.suffix


def collect(texts, label):
    rendered = sorted((render(t) for t in texts), key=len)
    out, t0 = [], time.time()
    for i in range(0, len(rendered), a.batch):
        enc = tok(rendered[i:i + a.batch], return_tensors="pt", padding=True, add_special_tokens=False).to(a.device)
        last = enc["attention_mask"].sum(1) - 1
        with torch.no_grad():
            hs = model(**enc, output_hidden_states=True).hidden_states
        rows = torch.arange(len(last), device=last.device)
        # (batch, 3 positions, states, hidden)
        out.append(torch.stack([torch.stack([h[rows, last - k] for h in hs], dim=1) for k in (2, 1, 0)], dim=1).float().cpu())
        print(f"{label} {i + len(last)}/{len(rendered)} tokens {enc['input_ids'].shape[1]} states {len(hs)} {time.time() - t0:.0f} s", flush=True)
    return torch.cat(out)


read = lambda path: [json.loads(l)["text"] for l in open(path)][:a.n]
harmful, harmless = read(a.harmful), read(a.harmless)
print("tail of a rendered prompt:", repr(render(harmful[0])[-120:].replace(harmful[0], "<PROMPT>")))
torch.save({"harmful": collect(harmful, "harmful"), "harmless": collect(harmless, "harmless"),
            "effort": a.effort, "system": a.system, "suffix": a.suffix, "n": a.n, "dtype": a.dtype}, a.out)
print("saved", a.out)
