"""LoRA fine-tune of the attention projections of an Inkling 2 loop checkpoint.

  finetune.py MODEL_DIR CONFIG.json TRAIN.jsonl HELDOUT.jsonl OUT_DIR
              [--device cuda:0] [--dtype bfloat16] [--max-steps N] [--batch-size N] [--grad-accum N]
              [--limit N] [--heldout N] [--eval-batch N] [--threads N] [--expert-checkpoint] [--save-every N]
              [--logit-chunk N] [--token-budget N] [--trace-memory] [--resume] [--stop-after N]

The model is loaded through packed.py, which keeps the routed experts in their published 4-bit and
8-bit form, so the base fits a 24 GB GPU. The experts are not trained. Each attention query, key,
value and output projection gets a low-rank adapter held in float32. Layers are run under gradient
checkpointing, so the graph of one layer visit is alive at a time.

Rows are rendered with the model's chat template and labelled by the pipeline's response_mask
module, as the pipeline's fine-tune stage does: the loss is taken on what the model generates and
on nothing else. The output projection to the vocabulary is applied at the trained positions only.

Memory above the loaded model grows with the padded tokens of a forward pass (rows * width). With
--token-budget the rows of each optimizer step are regrouped, shortest first, into forward passes
of at most that many padded tokens, and each pass is weighted by its share of the step's rows. The
rows a step trains on do not change. --trace-memory prints the peak of every pass. --resume
continues from the state saved in OUT_DIR at the last --save-every step; --stop-after saves and exits
at a step, which the test of the resume path uses.

OUT_DIR receives adapter.safetensors (`<checkpoint key>.lora_A`, `<checkpoint key>.lora_B`, and
the metadata value `scale`, the form `edit.py merge` reads), finetune_progress.json while the run
is going and finetune.json at the end.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))         # packed.py; under `python -I` the script's directory is not on the path
sys.path.insert(0, str(HERE.parent))  # response_mask.py and common.py

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

import packed  # noqa: E402
import response_mask  # noqa: E402
from common import with_generation_prefix  # noqa: E402

TARGETS = {"q_proj": "wq_du", "k_proj": "wk_dv", "v_proj": "wv_dv", "o_proj": "wo_ud"}
CHECKPOINT_KEY = "model.llm.layers.{}.attn.{}.weight"
IGNORE = response_mask.IGNORE


class LoRA(nn.Module):
    """A frozen linear layer plus scale * B A, with A and B in float32."""

    def __init__(self, base, r, alpha, generator):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.in_features, self.out_features = base.in_features, base.out_features
        bound = 1 / math.sqrt(base.in_features)
        A = (torch.rand(r, base.in_features, generator=generator) * 2 - 1) * bound
        self.lora_A = nn.Parameter(A.to(base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return self.base(x) + delta.to(x.dtype)


def template_kwargs(cfg, rec):
    """The config's chat template arguments, with a row's own (e.g. its reasoning effort) on top."""
    return {**cfg.get("chat_template_kwargs", {}), **rec.get("chat_template_kwargs", {})}


def layer_set(spec, n):
    """Layer indexes from "all" or a list such as "4-23" or "0-3,8"."""
    if spec in (None, "", "all"):
        return set(range(n))
    out = set()
    for part in str(spec).split(","):
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    if not out <= set(range(n)):
        raise SystemExit(f"finetune.lora_layers {spec}: the model has layers 0 to {n - 1}")
    return out


def render(tok, cfg, rec):
    msgs = [{"role": "system", "content": cfg["system_prompt"] + rec.get("system_suffix", "")}] + rec["messages"]
    text = tok.apply_chat_template(msgs, tools=rec["tools"], tokenize=False, add_generation_prompt=False,
                                   **template_kwargs(cfg, rec))
    return with_generation_prefix(text, cfg.get("generation_prefix"))


def last_span_only(labels):
    """Keep the labels of the last trained run of a row: the final answer or tool call."""
    out, i = [IGNORE] * len(labels), len(labels) - 1
    while i >= 0 and labels[i] == IGNORE:
        i -= 1
    while i >= 0 and labels[i] != IGNORE:
        out[i] = labels[i]
        i -= 1
    return out


def collate(rows, pad, device):
    width = max(len(r["input_ids"]) for r in rows)
    fill = lambda key, value: torch.tensor([r[key] + [value] * (width - len(r[key])) for r in rows], device=device)
    return fill("input_ids", pad), fill("attention_mask", 0), fill("labels", IGNORE)


def schedule(rows, size, count, rng):
    """`count` batches of row indexes. Rows of similar length share a batch, which keeps padding low."""
    out = []
    while len(out) < count:
        order = list(range(len(rows)))
        rng.shuffle(order)
        for i in range(0, len(order), size * 16):
            pool = sorted(order[i:i + size * 16], key=lambda j: len(rows[j]["input_ids"]))
            groups = [pool[k:k + size] for k in range(0, len(pool), size)]
            rng.shuffle(groups)
            out.extend(groups)
    return out[:count]


def pack(lengths, budget):
    """Positions grouped shortest first so that rows * width of a group stays within the budget.
    A row over the budget on its own forms its own group."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    groups = [[]]
    for i in order:
        if groups[-1] and (len(groups[-1]) + 1) * lengths[i] > budget:
            groups.append([])
        groups[-1].append(i)
    return groups


def arguments(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir"); ap.add_argument("config"); ap.add_argument("train"); ap.add_argument("heldout"); ap.add_argument("out_dir")
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-steps", type=int); ap.add_argument("--batch-size", type=int); ap.add_argument("--grad-accum", type=int)
    ap.add_argument("--limit", type=int, help="use the first N training rows (smoke tests)")
    ap.add_argument("--heldout", type=int, default=100, dest="n_heldout", help="held-out rows per source; 0 skips the measure")
    ap.add_argument("--eval-batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--expert-checkpoint", action="store_true",
                    help="recompute each expert in the backward pass and keep no expanded expert weight in the graph")
    ap.add_argument("--keep-expanded", action="store_true",
                    help="keep every expert at 16 bits once expanded (about 49 GB more GPU memory, much faster passes)")
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--logit-chunk", type=int, default=512)
    ap.add_argument("--token-budget", type=int, default=0,
                    help="regroup each step's rows into forward passes of at most this many padded tokens (rows * width)")
    ap.add_argument("--trace-memory", action="store_true", help="print rows, width and peak GPU memory of every forward pass")
    ap.add_argument("--resume", action="store_true", help="continue from state.pt and adapter.safetensors in OUT_DIR")
    ap.add_argument("--stop-after", type=int, default=0, help="save and exit after this step, to be resumed later")
    return ap.parse_args(argv)


def main(argv=None):
    import transformers
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    a = arguments(argv)
    cfg = json.loads(Path(a.config).read_text())
    ft = dict(cfg["finetune"])
    for key, value in (("max_steps", a.max_steps), ("batch_size", a.batch_size), ("grad_accum", a.grad_accum)):
        if value:
            ft[key] = value
    mask = ft["response_mask"]
    if response_mask.check(mask):
        sys.exit("; ".join(response_mask.check(mask)))
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "finetune_progress.json"
    curve = []

    def progress(phase, step, t0=None):
        tmp = progress_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"phase": phase, "step": step, "max_steps": ft["max_steps"],
                                   "train_seconds": round(time.time() - t0, 1) if t0 else 0,
                                   "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "loss_curve": curve}))
        tmp.replace(progress_path)

    progress("loading", 0)
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(ft["seed"])
    rng = random.Random(ft["seed"])
    t_start = time.time()
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0

    rows, skipped, by_source = [], 0, {}
    for line in Path(a.train).read_text().splitlines()[:a.limit]:
        rec = json.loads(line)
        enc = response_mask.encode(tok, render(tok, cfg, rec), mask)
        if len(enc["input_ids"]) > ft["max_seq_length"]:
            skipped += 1
            continue
        enc["source"] = rec["source"]
        rows.append(enc)
        by_source[rec["source"]] = by_source.get(rec["source"], 0) + 1
    trained = sum(sum(x != IGNORE for x in r["labels"]) for r in rows)
    empty = sum(all(x == IGNORE for x in r["labels"]) for r in rows)
    print(f"training rows {len(rows)} {by_source}; skipped over length {skipped}; "
          f"{trained} of {sum(len(r['input_ids']) for r in rows)} tokens are trained on", flush=True)
    if empty:
        sys.exit(f"{empty} training rows have no token to train on; finetune.response_mask does not match "
                 "the text the chat template renders")
    held = {}
    if a.n_heldout:
        for line in Path(a.heldout).read_text().splitlines():
            rec = json.loads(line)
            enc = response_mask.encode(tok, render(tok, cfg, rec), mask)
            enc["labels"] = last_span_only(enc["labels"])
            bucket = held.setdefault(rec["source"], [])
            if len(enc["input_ids"]) <= ft["max_seq_length"] and len(bucket) < a.n_heldout:
                bucket.append(enc)

    model = packed.load(a.model_dir, device=a.device, dtype=getattr(torch, a.dtype))
    for p in model.parameters():
        p.requires_grad_(False)
    layers = model.model.language_model.layers
    generator = torch.Generator().manual_seed(ft["seed"])
    adapters = {}
    modules = ft.get("lora_modules", list(TARGETS))
    if not set(modules) <= set(TARGETS):
        raise SystemExit(f"finetune.lora_modules: each is one of {', '.join(TARGETS)}")
    chosen = layer_set(ft.get("lora_layers"), len(layers))
    for i, layer in enumerate(layers):
        layer.mlp.experts.checkpoint = a.expert_checkpoint
        layer.mlp.experts.keep_expanded = a.keep_expanded
        if i not in chosen:
            continue
        for module, name in TARGETS.items():
            if module not in modules:
                continue
            holder = getattr(layer.self_attn, module)
            holder.linear = LoRA(holder.linear, ft["lora_r"], ft["lora_alpha"], generator)
            adapters[CHECKPOINT_KEY.format(i, name)] = holder.linear
    params = [p for m in adapters.values() for p in (m.lora_A, m.lora_B)]
    print(f"adapters {len(adapters)}, trainable parameters {sum(p.numel() for p in params)}", flush=True)
    if hasattr(model, "activation_checkpointing_enable"):  # the name from transformers 5.24 on
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    head, softcap = model.lm_head, model.logit_softcap
    cuda = a.device.startswith("cuda")

    def batch_loss(batch, backward_scale=None):
        """Mean loss over the trained tokens of a batch. With backward_scale, also backpropagates
        backward_scale times that loss. The vocabulary projection runs in chunks, each freed
        before the next, and the gradient is carried into the model through the selected states."""
        ids, attention, labels = collate(batch, pad, a.device)
        hidden = model.model(input_ids=ids, attention_mask=attention, use_cache=False).last_hidden_state
        target = labels[:, 1:]
        keep = target != IGNORE
        states, target = hidden[:, :-1][keep], target[keep]
        n = target.numel()
        leaf = states.detach().requires_grad_(backward_scale is not None)
        total = 0.0
        for i in range(0, n, a.logit_chunk):
            logits = softcap(head(leaf[i:i + a.logit_chunk]).float())
            loss = F.cross_entropy(logits, target[i:i + a.logit_chunk], reduction="sum")
            if backward_scale is not None:
                (loss * (backward_scale / n)).backward()
            total += float(loss.detach())
        if backward_scale is not None:
            states.backward(leaf.grad)
        return total / n, n

    def heldout_loss():
        model.eval()
        out = {}
        with torch.no_grad():
            for source, items in held.items():
                items = sorted(items, key=lambda r: len(r["input_ids"]))
                total = count = 0
                for i in range(0, len(items), a.eval_batch):
                    loss, n = batch_loss(items[i:i + a.eval_batch])
                    total, count = total + loss * n, count + n
                out[source] = {"examples": len(items), "answer_tokens": count, "mean_loss": round(total / count, 4),
                               "perplexity": round(math.exp(total / count), 3)}
        return out

    def save():
        tensors = {}
        for key, m in adapters.items():
            tensors[key + ".lora_A"] = m.lora_A.detach().float().cpu().contiguous()
            tensors[key + ".lora_B"] = m.lora_B.detach().float().cpu().contiguous()
        tmp = out_dir / "adapter.tmp"
        save_file(tensors, str(tmp), metadata={"scale": repr(ft["lora_alpha"] / ft["lora_r"]), "r": str(ft["lora_r"]),
                                               "alpha": str(ft["lora_alpha"])})
        tmp.replace(out_dir / "adapter.safetensors")

    state_path = out_dir / "state.pt"
    state = None
    if a.resume and state_path.exists() and (out_dir / "adapter.safetensors").exists():
        from safetensors.torch import load_file
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["settings"] != json.dumps(ft, sort_keys=True) or state["rows"] != len(rows):
            sys.exit("the saved state was made with other settings or other rows")
        saved = load_file(str(out_dir / "adapter.safetensors"))
        with torch.no_grad():
            for key, m in adapters.items():
                m.lora_A.copy_(saved[key + ".lora_A"])
                m.lora_B.copy_(saved[key + ".lora_B"])
        print(f"resuming after step {state['step']}", flush=True)

    progress("heldout", 0)
    if state:
        before = json.loads(state["before"])
    else:
        before = heldout_loss() if held else None
    if before:
        print(f"held-out loss before: {before} ({time.time() - t_start:.0f} s)", flush=True)

    optimizer = torch.optim.AdamW(params, lr=ft["learning_rate"], weight_decay=0.01)
    steps, warmup = ft["max_steps"], min(10, max(ft["max_steps"] - 1, 0))
    rate = lambda step: (step + 1) / (warmup + 1) if step < warmup else max(0.0, (steps - step) / max(1, steps - warmup))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    plan = schedule(rows, ft["batch_size"], steps * ft["grad_accum"], rng)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    model.train()
    t0, window, losses, first, passes = time.time(), [], [], 0, 0
    if state:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        first, losses, window, passes = state["step"], list(state["losses"]), list(state["window"]), state["passes"]
        curve.extend(json.loads(state["curve"]))
        t0 -= state["train_seconds"]

    def save_state(step):
        tmp = out_dir / "state.tmp"
        torch.save({"step": step, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "losses": losses, "window": window, "passes": passes, "curve": json.dumps(curve),
                    "before": json.dumps(before), "settings": json.dumps(ft, sort_keys=True), "rows": len(rows),
                    "train_seconds": time.time() - t0}, tmp)
        tmp.replace(state_path)

    progress("training", first, t0)
    for step in range(first, steps):
        step_loss = 0.0
        groups = [plan[step * ft["grad_accum"] + k] for k in range(ft["grad_accum"])]
        if a.token_budget:
            picked = [j for group in groups for j in group]
            groups = [[picked[i] for i in g] for g in pack([len(rows[j]["input_ids"]) for j in picked], a.token_budget)]
        count = sum(len(g) for g in groups)
        for group in groups:
            if a.trace_memory and cuda:
                torch.cuda.reset_peak_memory_stats()
                held_now = torch.cuda.memory_allocated() / 1e9
            loss, _ = batch_loss([rows[j] for j in group], len(group) / count)
            if a.trace_memory and cuda:
                print(f"  pass rows {len(group)} width {max(len(rows[j]['input_ids']) for j in group)} "
                      f"held {held_now:.2f} GB peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
            step_loss += loss * len(group) / count
            passes += 1
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if not math.isfinite(step_loss) or not math.isfinite(norm):
            sys.exit(f"step {step + 1}: loss {step_loss}, gradient norm {norm}")
        window.append(step_loss)
        losses.append(step_loss)
        if (step + 1) % 10 == 0 or step + 1 == steps:
            curve.append({"step": step + 1, "loss": round(sum(window) / len(window), 4)})
            window = []
            peak = f", peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB" if cuda else ""
            print(f"step {step + 1}/{steps} loss {curve[-1]['loss']} gradient norm {norm:.3f} "
                  f"{time.time() - t0:.0f} s{peak}", flush=True)
        elif step - first < 3:
            print(f"step {step + 1}/{steps} loss {step_loss:.4f} gradient norm {norm:.3f} {time.time() - t0:.0f} s, "
                  f"{len(groups)} passes", flush=True)
        if (a.save_every and (step + 1) % a.save_every == 0) or step + 1 == a.stop_after:
            save()
            save_state(step + 1)
        if step + 1 == a.stop_after:
            sys.exit(f"stopped after step {step + 1}; continue with --resume")
        progress("training", step + 1, t0)
    train_seconds = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9 if cuda else None
    save()
    progress("heldout", steps, t0)
    after = heldout_loss() if held else None
    if after:
        print(f"held-out loss after: {after}", flush=True)

    record = {
        "stage": "finetune", "tool": f"stage-owned LoRA, torch {torch.__version__}, transformers {transformers.__version__}",
        "base": Path(a.model_dir).name, "method": f"LoRA on the attention {', '.join(modules)} projections of layers "
        f"{ft.get('lora_layers', 'all')}; experts kept packed and frozen", "settings": ft, "device": a.device, "dtype": a.dtype,
        "rows": len(rows), "tool_rows": by_source.get("tools", 0),
        "tool_fraction": round(by_source.get("tools", 0) / len(rows), 3), "rows_by_source": by_source,
        "response_mask": mask, "trained_tokens": trained, "skipped_over_length": skipped,
        "adapters": len(adapters), "trainable_parameters": sum(p.numel() for p in params),
        "steps": steps, "final_train_loss": round(sum(losses) / len(losses), 4), "loss_curve": curve,
        "heldout_before": before, "heldout_after": after,
        "train_seconds": round(train_seconds, 1), "peak_gpu_memory_gb": round(peak, 2) if peak else None,
        "expert_checkpoint": a.expert_checkpoint, "keep_expanded": a.keep_expanded, "token_budget": a.token_budget or None, "forward_passes": passes,
        "adapter": "adapter.safetensors",
        "total_seconds": round(time.time() - t_start, 1),
    }
    (out_dir / "finetune.json").write_text(json.dumps(record, indent=2))
    progress("done", steps, t0)
    print(json.dumps({k: v for k, v in record.items() if k != "loss_curve"}, indent=2))


if __name__ == "__main__":
    main()
